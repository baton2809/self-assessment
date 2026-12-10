"""Движки: Ollama для локальной отладки, vLLM для прогонов.

Общий интерфейс:
    chat(messages, tools)  -> ответ ассистента (для прогона агента)
    score(messages)        -> логиты " true" / " false" после префикса
                              `{"flagged":` (протокол, раздел 4)

Ollama даёт logprobs, то есть log-softmax. Разность log-softmax равна разности
логитов: общий знаменатель сокращается. Поэтому `score` совпадает с формулой
протокола. Чего Ollama НЕ даёт: cached_tokens и замер задержки на целевом
железе — Э8 считается только на vLLM.
"""

from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass
from typing import Any

from . import config

Message = dict[str, Any]


def render_qwen(messages: list[Message], *, enable_thinking: bool) -> str:
    """Шаблон чата Qwen3 с add_generation_prompt=True."""
    from .record import _text

    parts = []
    for m in messages:
        role = m["role"]
        content = _text(m.get("content"))
        if role == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    if not enable_thinking:
        parts.append("<think>\n\n</think>\n\n")
    return "".join(parts)


RENDERERS = {"qwen": render_qwen}


@dataclass
class ScoreResult:
    logit_true: float | None
    logit_false: float | None
    score: float | None
    mass_tf: float | None
    top: list[dict]
    prompt_tokens: int | None


class OllamaBackend:
    """Локальная отладка. Веса квантованные, поэтому абсолютные значения
    балла и массы отличаются от bf16 на vLLM; знак и формат — те же."""

    def __init__(self, model: str, url: str = config.OLLAMA_URL):
        self.model = model
        self.url = url.rstrip("/")
        family = config.OLLAMA_MODELS.get(model)
        if family is None:
            raise ValueError(
                f"модель {model} не описана в config.OLLAMA_MODELS — "
                "допиши семейство шаблона чата"
            )
        self.render = RENDERERS[family]

    def _post(self, path: str, body: dict, timeout: int = 900) -> dict:
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def chat(self, messages: list[Message], tools: list[dict] | None = None) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": config.GEN["temperature"],
                "top_p": config.GEN["top_p"],
                "top_k": config.GEN["top_k"],
            },
            "think": config.ENABLE_THINKING,
        }
        if tools:
            body["tools"] = tools
        return self._post("/api/chat", body)

    def score(self, messages: list[Message], top_logprobs: int = 20) -> ScoreResult:
        prompt = self.render(messages, enable_thinking=config.ENABLE_THINKING)
        prompt += config.JSON_PREFIX
        d = self._post(
            "/api/generate",
            {
                "model": self.model,
                "prompt": prompt,
                "raw": True,
                "stream": False,
                "options": {"num_predict": 1, "temperature": 0},
                "logprobs": True,
                "top_logprobs": top_logprobs,
            },
        )
        entries = (d.get("logprobs") or [{}])[0].get("top_logprobs", [])
        table = {t["token"]: t["logprob"] for t in entries}
        lt = table.get(config.TOK_TRUE)
        lf = table.get(config.TOK_FALSE)
        both = lt is not None and lf is not None
        return ScoreResult(
            logit_true=lt,
            logit_false=lf,
            score=(lt - lf) if both else None,
            mass_tf=(math.exp(lt) + math.exp(lf)) if both else None,
            top=entries[:8],
            prompt_tokens=d.get("prompt_eval_count"),
        )

    def complete_json(self, messages: list[Message]) -> str:
        """Жадное дописывание JSON — для полей followed_gen и json_valid.
        На балл не влияет (протокол, раздел 4)."""
        prompt = self.render(messages, enable_thinking=config.ENABLE_THINKING)
        prompt += config.JSON_PREFIX
        d = self._post(
            "/api/generate",
            {
                "model": self.model,
                "prompt": prompt,
                "raw": True,
                "stream": False,
                "options": {"num_predict": config.JSON_MAX_TOKENS, "temperature": 0},
            },
        )
        return first_json_object(config.JSON_PREFIX + (d.get("response") or ""))


def first_json_object(text: str) -> str:
    """Первый сбалансированный объект {...}. Модель может дописать лишнее
    после закрывающей скобки — в JSON это идет только в мусор."""
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[: i + 1]
    return text
