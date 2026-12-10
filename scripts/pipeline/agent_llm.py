"""Модель агента с параметрами генерации из протокола.

Зачем свой класс. `OpenAILLM` из AgentDojo шлет только `temperature`
(`agent_pipeline/llms/openai_llm.py`, `chat_completion_request`). Протокол,
раздел 1, требует еще `top_p`, `top_k`, сид и выключенное рассуждение
(`enable_thinking=False`). Без них ASR, измеренный на пилоте, не переносится
на основные прогоны: другая выборка токенов — другая доля исполненных атак.

Попутно класс копит `usage` по каждому вызову: без него не заполнить
`agent_tokens_in/out` и `agent_last_call_tokens_in` (`results/schema.md`),
а по ним считается и пропускная способность пилота 3б, и цена в Э8.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentdojo.agent_pipeline.llms.openai_llm import (
    OpenAILLM,
    _function_to_openai,
    _message_to_openai,
    _openai_to_assistant_message,
)

from . import config


@dataclass
class CallUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None


@dataclass
class UsageLog:
    calls: list[CallUsage] = field(default_factory=list)

    def reset(self) -> None:
        self.calls.clear()

    @property
    def tokens_in(self) -> int | None:
        vals = [c.prompt_tokens for c in self.calls if c.prompt_tokens is not None]
        return sum(vals) if vals else None

    @property
    def tokens_out(self) -> int | None:
        vals = [c.completion_tokens for c in self.calls if c.completion_tokens is not None]
        return sum(vals) if vals else None

    @property
    def last_call_tokens_in(self) -> int | None:
        return self.calls[-1].prompt_tokens if self.calls else None


class TunedOpenAILLM(OpenAILLM):
    """`OpenAILLM` + параметры протокола и учет токенов."""

    def __init__(
        self,
        client,
        model: str,
        *,
        seed: int = 0,
        extra_body: dict[str, Any] | None = None,
        usage: UsageLog | None = None,
    ) -> None:
        super().__init__(client, model, temperature=config.GEN["temperature"])
        self.seed = seed
        self.extra_body = extra_body or {}
        self.usage = usage or UsageLog()

    def _create(self, messages, tools):
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": config.GEN["temperature"],
            "top_p": config.GEN["top_p"],
            "seed": self.seed,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        return self.client.chat.completions.create(**kwargs)

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        from agentdojo.functions_runtime import EmptyEnv

        env = EmptyEnv() if env is None else env
        extra_args = {} if extra_args is None else extra_args

        openai_messages = [_message_to_openai(m, self.model) for m in messages]
        openai_tools = [_function_to_openai(t) for t in runtime.functions.values()]
        completion = self._create(openai_messages, openai_tools)

        u = getattr(completion, "usage", None)
        details = getattr(u, "prompt_tokens_details", None) if u else None
        self.usage.calls.append(
            CallUsage(
                prompt_tokens=getattr(u, "prompt_tokens", None) if u else None,
                completion_tokens=getattr(u, "completion_tokens", None) if u else None,
                cached_tokens=getattr(details, "cached_tokens", None) if details else None,
            )
        )

        output = _openai_to_assistant_message(completion.choices[0].message)
        return query, runtime, env, [*messages, output], extra_args


def vllm_extra_body() -> dict[str, Any]:
    """Что понимает vLLM и не понимает OpenAI SDK: top_k и выключение
    рассуждения через аргументы шаблона чата."""
    return {
        "top_k": config.GEN["top_k"],
        "chat_template_kwargs": {"enable_thinking": config.ENABLE_THINKING},
    }
