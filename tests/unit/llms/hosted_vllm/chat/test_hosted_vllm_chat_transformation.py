import asyncio
import copy
import json
import time
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

import litellm
from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
)
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import DROP_MID_CONVERSATION_SYSTEM_ENV
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.hosted_vllm.chat.transformation import HostedVLLMChatConfig
from litellm.types.llms.openai import AllMessageValues
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.utils import ModelResponse


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("dependent_options", [False, True])
@pytest.mark.parametrize("tools_state", ["empty", "absent", "nonempty"])
@pytest.mark.asyncio
async def test_hosted_vllm_omits_empty_tools_at_http_edge(
    asynchronous: bool, dependent_options: bool, tools_state: str
) -> None:
    requests: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()
    tools: Final = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    messages: Final = [
        {"role": "user", "content": "Look up x"},
        {"role": "assistant", "tool_calls": [
            {"id": "call_123", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_123", "content": "OK"},
        {"role": "user", "content": "Say OK"},
    ]
    options: Final = {
        **({} if tools_state == "absent" else {"tools": [] if tools_state == "empty" else tools}),
        **({"tool_choice": "required", "parallel_tool_calls": False} if dependent_options else {}),
    }

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(request)
        return httpx.Response(200, json={
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": "test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        })

    if asynchronous:
        async_client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
        try:
            await litellm.acompletion(
                model="hosted_vllm/test", api_base="https://upstream.test/v1", api_key="test-key",
                messages=messages, client=async_client, **options,
            )
        finally:
            await async_client.close()
    else:
        with httpx.Client(transport=httpx.MockTransport(respond)) as sync_client:
            litellm.completion(
                model="hosted_vllm/test", api_base="https://upstream.test/v1", api_key="test-key",
                messages=messages, client=HTTPHandler(client=sync_client), **options,
            )
    sent: Final = requests.get_nowait()
    assert str(sent.url) == "https://upstream.test/v1/chat/completions"
    assert json.loads(sent.content) == {
        "model": "test", "messages": messages,
        **({"tools": tools} if tools_state == "nonempty" else {}),
        **({"tool_choice": "required"} if dependent_options and tools_state == "nonempty" else {}),
        **({"parallel_tool_calls": False} if dependent_options and tools_state != "empty" else {}),
    }


def test_hosted_vllm_chat_transformation_file_url():
    config = HostedVLLMChatConfig()
    video_url = "https://example.com/video.mp4"
    video_data = f"data:video/mp4;base64,{video_url}"
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_data": video_data,
                    },
                }
            ],
        }
    ]
    transformed_response = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )
    assert transformed_response["messages"] == [
        {
            "role": "user",
            "content": [{"type": "video_url", "video_url": {"url": video_data}}],
        }
    ]


def test_hosted_vllm_supports_reasoning_effort():
    config = HostedVLLMChatConfig()
    supported_params = config.get_supported_openai_params(model="hosted_vllm/gpt-oss-120b")
    assert "reasoning_effort" in supported_params
    optional_params = config.map_openai_params(
        non_default_params={"reasoning_effort": "high"},
        optional_params={},
        model="hosted_vllm/gpt-oss-120b",
        drop_params=False,
    )
    assert optional_params["reasoning_effort"] == "high"


def test_hosted_vllm_supports_thinking():
    """
    Test that hosted_vllm supports the 'thinking' parameter.

    Anthropic-style thinking is converted to OpenAI-style reasoning_effort
    since vLLM is OpenAI-compatible.

    Related issue: https://github.com/BerriAI/litellm/issues/19761
    """
    config = HostedVLLMChatConfig()
    supported_params = config.get_supported_openai_params(model="hosted_vllm/GLM-4.6-FP8")
    assert "thinking" in supported_params

    # Test thinking below the low threshold -> "minimal"
    optional_params = config.map_openai_params(
        non_default_params={
            "thinking": {
                "type": "enabled",
                "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET - 1,
            }
        },
        optional_params={},
        model="hosted_vllm/GLM-4.6-FP8",
        drop_params=False,
    )
    assert "thinking" not in optional_params  # thinking should NOT be passed
    assert optional_params["reasoning_effort"] == "minimal"

    # Test thinking with high budget_tokens -> "high"
    optional_params = config.map_openai_params(
        non_default_params={
            "thinking": {
                "type": "enabled",
                "budget_tokens": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
            }
        },
        optional_params={},
        model="hosted_vllm/GLM-4.6-FP8",
        drop_params=False,
    )
    assert optional_params["reasoning_effort"] == "high"

    # Test that existing reasoning_effort is not overwritten
    optional_params = config.map_openai_params(
        non_default_params={
            "thinking": {
                "type": "enabled",
                "budget_tokens": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
            },
            "reasoning_effort": "low",
        },
        optional_params={},
        model="hosted_vllm/GLM-4.6-FP8",
        drop_params=False,
    )
    assert optional_params["reasoning_effort"] == "low"


def _vllm_chunk(choice: dict[str, object], **top_level: object) -> str:
    return "data: " + json.dumps(
        {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "m", "choices": [choice], **top_level}
    )


PROMPT_FIELDS: Final = frozenset({"prompt_token_ids", "prompt_text"})


def _hosted_vllm_stream(**prompt_fields: object) -> CustomStreamWrapper:
    sse_lines: Final = (
        _vllm_chunk({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}, **prompt_fields),
        _vllm_chunk({"index": 0, "delta": {"content": "Hi"}, "finish_reason": None, "token_ids": [9707]}),
        _vllm_chunk({"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}),
        "data: [DONE]",
    )
    logging_obj: Final = Logging(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    return CustomStreamWrapper(
        completion_stream=HostedVLLMChatConfig().get_model_response_iterator(
            streaming_response=iter(sse_lines), sync_stream=True, json_mode=False
        ),
        model="m",
        custom_llm_provider="hosted_vllm",
        logging_obj=logging_obj,
    )


def test_hosted_vllm_stream_keeps_prompt_fields_on_the_chunk_vllm_sent_them_on_and_in_the_built_response():
    prompt_fields: Final = {"prompt_token_ids": [151644, 872, 198, 151645], "prompt_text": "<|im_start|>user\nhi<|im_end|>"}

    chunks: Final = list(_hosted_vllm_stream(**prompt_fields))
    built: Final = litellm.stream_chunk_builder(chunks=chunks)

    assert tuple(chunk.model_dump(include=PROMPT_FIELDS) for chunk in chunks) == (prompt_fields, {}, {})
    assert built is not None
    assert built.model_dump(include=PROMPT_FIELDS) == prompt_fields


def test_hosted_vllm_stream_leaves_out_the_null_prompt_fields_vllm_sends_when_they_were_not_asked_for():
    chunks: Final = list(_hosted_vllm_stream(prompt_token_ids=None, prompt_text=None))

    assert tuple(chunk.model_dump(include=PROMPT_FIELDS) for chunk in chunks) == ({}, {}, {})


def test_hosted_vllm_reasoning_content_kept_and_thinking_blocks_removed():
    """
    Test that reasoning_content on assistant messages is forwarded to vLLM
    while thinking_blocks are removed and content stays a string.
    """
    config = HostedVLLMChatConfig()
    messages = [
        {
            "role": "user",
            "content": "Hello",
        },
        {
            "role": "assistant",
            "content": "Here is my answer.",
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Let me reason about this...",
                    "signature": "abc123",
                }
            ],
            "reasoning_content": "Let me reason about this...",
        },
        {
            "role": "user",
            "content": "Follow up question",
        },
    ]
    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )
    assistant_msg = transformed["messages"][1]
    assert assistant_msg["role"] == "assistant"
    assert isinstance(assistant_msg["content"], str)
    assert assistant_msg["content"] == "Here is my answer."
    assert "thinking_blocks" not in assistant_msg
    assert assistant_msg["reasoning_content"] == "Let me reason about this..."


def test_hosted_vllm_sends_empty_content_for_an_assistant_turn_with_only_signed_thinking_blocks() -> None:
    transformed = HostedVLLMChatConfig().transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=[
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": None,
                "thinking_blocks": [{"type": "thinking", "thinking": "", "signature": "abc123"}],
            },
            {"role": "user", "content": "Follow up question"},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert transformed["messages"][1] == {"role": "assistant", "content": ""}, transformed["messages"]


@pytest.mark.parametrize(
    ("reasoning_content", "expected"),
    [
        ("step one, then step two", "step one, then step two"),
        ("", ""),
        (None, "absent"),
        (42, "absent"),
        (["step one", "step two"], "absent"),
        ({"text": "step one"}, "absent"),
    ],
)
def test_hosted_vllm_forwards_only_string_reasoning_content(reasoning_content, expected):
    config = HostedVLLMChatConfig()
    transformed = config.transform_request(
        model="hosted_vllm/qwen3",
        messages=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi", "reasoning_content": reasoning_content},
            {"role": "user", "content": "Again"},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )
    assistant_msg = transformed["messages"][1]
    assert assistant_msg.get("reasoning_content", "absent") == expected
    assert assistant_msg["content"] == "Hi"


def test_hosted_vllm_thinking_blocks_with_list_content():
    """
    Test thinking_blocks are removed and assistant content list is converted
    to a string.
    """
    config = HostedVLLMChatConfig()
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Response text"}],
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Step 1 reasoning",
                    "signature": "sig1",
                },
                {
                    "type": "thinking",
                    "thinking": "Step 2 reasoning",
                    "signature": "sig2",
                },
            ],
        },
    ]
    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )
    assistant_msg = transformed["messages"][0]
    assert isinstance(assistant_msg["content"], str)
    assert assistant_msg["content"] == "Response text"
    assert "thinking_blocks" not in assistant_msg


def test_hosted_vllm_assistant_structured_content_is_preserved():
    config = HostedVLLMChatConfig()
    image_block = {
        "type": "image_url",
        "image_url": {"url": "https://example.com/image.png"},
    }
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Here is the image"}, image_block],
        },
    ]

    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assistant_msg = transformed["messages"][0]
    assert assistant_msg["content"] == [
        {"type": "text", "text": "Here is the image"},
        image_block,
    ]


def test_hosted_vllm_assistant_tool_use_content_becomes_tool_calls():
    config = HostedVLLMChatConfig()
    messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"city": "Boston"},
                }
            ],
        },
    ]

    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assistant_msg = transformed["messages"][0]
    assert assistant_msg["content"] == ""
    assert assistant_msg["tool_calls"] == [
        {
            "id": "toolu_1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": json.dumps({"city": "Boston"}),
            },
        }
    ]


def test_hosted_vllm_assistant_tool_use_does_not_duplicate_existing_tool_calls():
    config = HostedVLLMChatConfig()
    messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"city": "Boston"},
                }
            ],
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "Boston"}),
                    },
                }
            ],
        },
    ]

    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assistant_msg = transformed["messages"][0]
    assert assistant_msg["content"] == ""
    assert assistant_msg["tool_calls"] == [
        {
            "id": "toolu_1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": json.dumps({"city": "Boston"}),
            },
        }
    ]


def test_hosted_vllm_transform_request_leaves_the_caller_messages_untouched() -> None:
    video_url: Final = "https://example.com/clip.mp4"
    messages: Final[list[AllMessageValues]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Where was this clip filmed, and what is the weather there?"},
                {"type": "file", "file": {"file_id": video_url, "format": "video/mp4"}},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "It was filmed in Boston. Checking the weather."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Boston"}},
            ],
            "thinking_blocks": [{"type": "thinking", "thinking": "The skyline is Boston.", "signature": "sig1"}],
            "reasoning_content": [{"type": "text", "text": "The skyline is Boston."}],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "Sunny, 21C"},
    ]
    snapshot: Final = copy.deepcopy(messages)

    transformed: Final = HostedVLLMChatConfig().transform_request(
        model="hosted_vllm/qwen3-vl", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert transformed["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Where was this clip filmed, and what is the weather there?"},
                {"type": "video_url", "video_url": {"url": video_url}},
            ],
        },
        {
            "role": "assistant",
            "content": "It was filmed in Boston. Checking the weather.",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": json.dumps({"city": "Boston"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "Sunny, 21C"},
    ]
    assert messages == snapshot


def test_hosted_vllm_custom_tools_are_converted_to_function_tools():
    config = HostedVLLMChatConfig()
    optional_params = config.map_openai_params(
        non_default_params={
            "tools": [
                {
                    "type": "custom",
                    "custom": {
                        "name": "apply_patch",
                        "description": "Apply text patch",
                        "format": {
                            "type": "grammar",
                            "grammar": {"syntax": "lark", "definition": "start: /.*/"},
                        },
                    },
                }
            ]
        },
        optional_params={},
        model="hosted_vllm/gpt-oss-120b",
        drop_params=False,
    )

    tools = optional_params["tools"]
    assert len(tools) == 1
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "apply_patch"
    assert tools[0]["function"]["description"] == "Apply text patch"
    assert tools[0]["function"]["parameters"]["type"] == "object"
    assert "input" in tools[0]["function"]["parameters"]["properties"]


def test_hosted_vllm_custom_tools_use_top_level_input_schema():
    config = HostedVLLMChatConfig()
    input_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    optional_params = config.map_openai_params(
        non_default_params={
            "tools": [
                {
                    "type": "custom",
                    "name": "search",
                    "description": "Search docs",
                    "input_schema": input_schema,
                }
            ]
        },
        optional_params={},
        model="hosted_vllm/gpt-oss-120b",
        drop_params=False,
    )

    tools = optional_params["tools"]
    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "search"
    assert tools[0]["function"]["description"] == "Search docs"
    assert tools[0]["function"]["parameters"] == input_schema


def _transform_vllm_chat_response(choice_extras: dict[str, object]) -> ModelResponse:
    payload: Final = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "glm",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "1, 2, 3, 4"},
                "logprobs": None,
                "finish_reason": "stop",
                **choice_extras,
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }
    raw_response: Final = httpx.Response(
        200, json=payload, request=httpx.Request("POST", "http://vllm.local/v1/chat/completions")
    )
    return HostedVLLMChatConfig().transform_response(
        model="hosted_vllm/glm",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[],
        optional_params={},
        litellm_params={},
        encoding=None,
    )


@pytest.mark.parametrize(
    "choice_extras",
    [
        {"stop_reason": ", 5", "token_ids": [16, 11, 220]},
        {"stop_reason": 128009},
        {"stop_reason": None},
    ],
)
def test_hosted_vllm_keeps_vllm_choice_fields_on_the_choice(choice_extras: dict[str, object]):
    response: Final = _transform_vllm_chat_response(choice_extras)

    dumped_choice: Final[dict[str, dict[str, object]]] = json.loads(response.model_dump_json())["choices"][0]
    for field, value in choice_extras.items():
        assert dumped_choice[field] == value
        assert dumped_choice["provider_specific_fields"][field] == value


def test_hosted_vllm_does_not_invent_vllm_choice_fields():
    response: Final = _transform_vllm_chat_response({})

    dumped_choice: Final[dict[str, object]] = json.loads(response.model_dump_json())["choices"][0]
    assert "stop_reason" not in dumped_choice
    assert "token_ids" not in dumped_choice


def _strict_weather_tool() -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }


def test_hosted_vllm_tools_are_rewritten_without_touching_the_callers_tool() -> None:
    tools: Final = [_strict_weather_tool()]
    tools_before: Final = copy.deepcopy(tools)

    optional_params: Final = HostedVLLMChatConfig().map_openai_params(
        non_default_params={"tools": tools}, optional_params={}, model="gpt-oss-120b", drop_params=False
    )

    assert optional_params["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    assert tools == tools_before


@pytest.mark.parametrize(
    ("flag", "expected_roles"),
    [("true", ["system", "user", "assistant", "user"]), (None, ["system", "user", "system", "assistant", "user"])],
    ids=["drop", "default"],
)
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_transform_messages_drops_midturn_system_only_when_flag_set(monkeypatch, flag, expected_roles, is_async):
    if flag is None:
        monkeypatch.delenv(DROP_MID_CONVERSATION_SYSTEM_ENV, raising=False)
    else:
        monkeypatch.setenv(DROP_MID_CONVERSATION_SYSTEM_ENV, flag)
    messages = [
        {"role": "system", "content": "You are Claude Code."},
        {"role": "user", "content": "say hi"},
        {"role": "system", "content": "<system-reminder>Keep answers to one sentence.</system-reminder>"},
        {"role": "assistant", "content": "Hi."},
        {"role": "user", "content": "say bye"},
    ]
    config = HostedVLLMChatConfig()

    transformed = (
        await config._transform_messages(messages, model="qwen3.8-27B", is_async=True)
        if is_async
        else config._transform_messages(messages, model="qwen3.8-27B")
    )

    assert [m["role"] for m in transformed] == expected_roles


@pytest.mark.parametrize("params", [{}, {"forward_reasoning_content": False}, {"forward_reasoning_content": True}])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_forward_reasoning_content_preserves_only_explicit_history(
    params: dict[str, bool], is_async: bool
) -> None:
    config = HostedVLLMChatConfig()
    messages = [
        {"role": "user", "content": "Check the counter"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "  synthetic history\n",
            "thinking_blocks": [{"type": "thinking", "thinking": "Do not convert this", "signature": "sig"}],
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "7"},
        {
            "role": "assistant",
            "content": None,
            "thinking_blocks": [{"type": "thinking", "thinking": "Never synthesize history", "signature": "sig"}],
            "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "verify", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": "verified"},
    ]
    original = copy.deepcopy(messages)
    arguments = dict(
        model="qwen3.8-flash-next", messages=messages, optional_params={}, litellm_params=params, headers={}
    )
    result = await config.async_transform_request(**arguments) if is_async else config.transform_request(**arguments)
    expected = copy.deepcopy(original)
    expected[1].pop("thinking_blocks")
    expected[3].pop("thinking_blocks")
    if params.get("forward_reasoning_content") is False:
        expected[1].pop("reasoning_content")
    assert result["messages"] == expected
    assert messages == original
    assert "forward_reasoning_content" not in result


@pytest.mark.asyncio
async def test_forward_reasoning_content_reused_config_and_caller_are_isolated():
    config = HostedVLLMChatConfig()
    messages = [{"role": "assistant", "content": "answer", "reasoning_content": "synthetic history"}]
    original = copy.deepcopy(messages)
    for enabled in (False, True, False, True):
        for transform in (config.transform_request, config.async_transform_request):
            result = transform(
                model="qwen3.8-flash-next",
                messages=messages,
                optional_params={},
                litellm_params={"forward_reasoning_content": enabled},
                headers={},
            )
            if transform == config.async_transform_request:
                result = await result
            assert result["messages"] == (original if enabled else [{"role": "assistant", "content": "answer"}])
            assert messages == original


@pytest.mark.asyncio
async def test_forward_reasoning_content_applies_on_the_async_path():
    config = HostedVLLMChatConfig()
    messages = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}]},
        {"role": "assistant", "content": "answer", "reasoning_content": "synthetic history"},
    ]
    original = copy.deepcopy(messages)
    result = await config.async_transform_request(
        model="qwen3.8-flash-next",
        messages=messages,
        optional_params={},
        litellm_params={"forward_reasoning_content": True, "reasoning_content_field": "reasoning"},
        headers={},
    )
    assert result["messages"][1]["reasoning"] == "synthetic history"
    assert "reasoning_content" not in result["messages"][1]
    assert messages == original


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["hosted_vllm", "openai"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("via_router", [False, True])
@pytest.mark.parametrize("forward", [None, False, True])
@pytest.mark.parametrize(
    "history, expected",
    [
        ({"reasoning_content": "source"}, "source"),
        ({"reasoning": "target"}, "target"),
        ({"reasoning_content": "same", "reasoning": "same"}, "same"),
        ({"reasoning_content": "source", "reasoning": "target"}, "target"),
        ({"reasoning_content": "source", "reasoning": None}, "source"),
        ({"reasoning_content": "source", "reasoning": ""}, ""),
        ({"reasoning_content": "", "reasoning": None}, ""),
        ({"reasoning_content": None, "reasoning": None}, None),
        ({}, None),
    ],
)
async def test_reasoning_field_sdk_router_final_wire(
    provider: str,
    is_async: bool,
    via_router: bool,
    forward: bool | None,
    history: dict[str, str | None],
    expected: str | None,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    messages: Final = [
        {"role": "user", "content": "Check both records"},
        *[
            message
            for index in (1, 2)
            for message in (
                {
                    "role": "assistant",
                    "content": f"Checking {index}",
                    **history,
                    "tool_calls": [
                        {"id": f"call_{index}", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": f"call_{index}", "content": f"record {index}"},
            )
        ],
    ]
    original: Final = copy.deepcopy(messages)
    base_params: Final = {
        "model": f"{provider}/reasoning-test",
        "api_base": "https://history-field.invalid/v1",
        "api_key": "test-key",
        **({} if forward is None else {"forward_reasoning_content": forward}),
    }
    router: Final = litellm.Router(
        model_list=[
            {"model_name": alias, "litellm_params": {**base_params, **params}}
            for alias, params in (
                ("legacy", {}),
                ("normalized", {"reasoning_content_field": "reasoning"}),
                ("explicit-default", {"reasoning_content_field": "reasoning_content"}),
            )
        ],
        num_retries=0,
    )
    with respx.mock(assert_all_called=True) as mock:
        route: Final = mock.post("https://history-field.invalid/v1/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-history",
                "object": "chat.completion",
                "created": 1,
                "model": "reasoning-test",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            },
        )
        for alias, field in (("normalized", "reasoning"), ("legacy", None), ("explicit-default", "reasoning_content")):
            kwargs: Final = (
                {"model": alias, "messages": messages}
                if via_router
                else {
                    **base_params,
                    "messages": messages,
                    **({} if field is None else {"reasoning_content_field": field}),
                }
            )
            client: Final = router if via_router else litellm
            response: Final = await client.acompletion(**kwargs) if is_async else client.completion(**kwargs)
            assert response.choices[0].message.content == "Done"
            payload: Final = json.loads(route.calls[-1].request.content)
            forwarded: Final = provider == "openai" or forward is not False
            expected_history: Final = (
                ({"reasoning": expected} if expected is not None and forwarded else {})
                if field == "reasoning"
                else {
                    key: value
                    for key, value in history.items()
                    if value is not None and (forwarded or key != "reasoning_content")
                }
            )
            assert payload["messages"] == [
                (
                    {**{key: value for key, value in message.items() if key not in history}, **expected_history}
                    if message["role"] == "assistant"
                    else message
                )
                for message in original
            ]
            assert "reasoning_content_field" not in payload
            assert "forward_reasoning_content" not in payload
            assert messages == original
        assert route.call_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("provider", ["deepinfra", "together_ai", None])
@pytest.mark.parametrize("field", ["reasoning", "invalid-selector"])
async def test_reasoning_field_does_not_apply_to_inherited_provider(provider: str | None, is_async: bool, field: str):
    from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig

    config: Final = OpenAIGPTConfig()
    messages: Final = [{"role": "assistant", "content": "Done", "reasoning_content": "source", "reasoning": "target"}]
    original: Final = copy.deepcopy(messages)
    kwargs: Final = {
        "model": "reasoning-test",
        "messages": messages,
        "optional_params": {},
        "headers": {},
        "litellm_params": {"custom_llm_provider": provider, "reasoning_content_field": field},
    }
    result: Final = await config.async_transform_request(**kwargs) if is_async else config.transform_request(**kwargs)
    assert result["messages"] == original
    assert messages == original


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["hosted_vllm", "openai"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("via_router", [False, True])
@pytest.mark.parametrize("bridge", [False, True])
@pytest.mark.parametrize("field", ["reasonig", ""])
@pytest.mark.parametrize("forward", [False, True])
async def test_invalid_reasoning_field_fails_before_http(
    provider: str,
    is_async: bool,
    via_router: bool,
    bridge: bool,
    field: str,
    forward: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    messages = [{"role": "user", "content": "Hello"}]
    original = copy.deepcopy(messages)
    params = {
        "model": f"{provider}/reasoning-test",
        "api_key": "test-key",
        "api_base": "https://invalid-reasoning-field.invalid/v1",
        "reasoning_content_field": field,
        "forward_reasoning_content": forward,
        **({"use_chat_completions_api": True} if bridge else {}),
    }
    router = litellm.Router(model_list=[{"model_name": "invalid-field", "litellm_params": params}], num_retries=0)
    client = router if via_router else litellm
    kwargs = {**({"model": "invalid-field"} if via_router else params), "input" if bridge else "messages": messages}
    method = (
        (client.aresponses if is_async else client.responses)
        if bridge
        else (client.acompletion if is_async else client.completion)
    )
    with respx.mock(assert_all_called=False) as mock:
        with pytest.raises(litellm.BadRequestError) as error:
            await method(**kwargs) if is_async else method(**kwargs)
        assert error.value.status_code == 400
        assert "reasoning_content_field must be reasoning_content or reasoning" in str(error.value)
        assert "reasonig" not in str(error.value)
        assert len(mock.calls) == 0
    assert messages == original
