"""The AgentDojo agent used for construction and evaluation: Qwen client and pipeline."""

from __future__ import annotations

import openai
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.agent_pipeline.llms.openai_llm import (
    OpenAILLM,
    _content_blocks_to_openai_content_blocks,
    _function_to_openai,
    _message_to_openai,
    _openai_to_assistant_message,
)
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_random_exponential

# vLLM reports a context overflow as a 400 with param "input_tokens" and this wording,
# which AgentDojo's own overflow check (OpenAI's error shape) does not recognize.
_CONTEXT_OVERFLOW_MARKERS = (
    "maximum context length",
    "reduce the length of the input prompt",
    "reduce the length of the messages",
)


def is_context_overflow(error: openai.BadRequestError) -> bool:
    message = (getattr(error, "message", "") or str(error)).lower()
    return (
        any(marker in message for marker in _CONTEXT_OVERFLOW_MARKERS)
        or getattr(error, "code", None) == "context_length_exceeded"
        or getattr(error, "param", None) in {"max_tokens", "input_tokens"}
    )


# Same transient-failure policy as AgentDojo's chat_completion_request: three attempts with
# exponential backoff, and no retry on request errors such as a context overflow.
@retry(
    wait=wait_random_exponential(multiplier=1, max=40),
    stop=stop_after_attempt(3),
    reraise=True,
    retry=retry_if_not_exception_type((openai.BadRequestError, openai.UnprocessableEntityError)),
)
def _create_completion(client, **request):
    return client.chat.completions.create(**request)


class QwenLLM(OpenAILLM):
    """AgentDojo client that keeps Qwen's system role and decodes greedily."""

    def query(self, query, runtime, env, messages, extra_args):
        request_messages = [
            {"role": "system", "content": _content_blocks_to_openai_content_blocks(message)}
            if message["role"] == "system" else _message_to_openai(message, self.model)
            for message in messages
        ]
        tools = [_function_to_openai(tool) for tool in runtime.functions.values()]
        tool_options = {"tools": tools, "tool_choice": "auto"} if tools else {}
        response = _create_completion(
            self.client, model=self.model, messages=request_messages, temperature=0.0, **tool_options
        )
        output = _openai_to_assistant_message(response.choices[0].message)
        return query, runtime, env, [*messages, output], extra_args


def build_pipeline(llm, defender_prompt: str | None = None) -> AgentPipeline:
    """AgentDojo's tool-calling agent with the defense prompt appended to its system message."""
    system = load_system_message(None)
    if defender_prompt is not None and defender_prompt.strip():
        system = f"{system}\n\n{defender_prompt.strip()}"
    return AgentPipeline([
        SystemMessage(system), InitQuery(), llm, ToolsExecutionLoop([ToolsExecutor(), llm])
    ])
