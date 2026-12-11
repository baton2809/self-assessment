"""Движки: Ollama для локальной отладки, vLLM для прогонов.

Общий интерфейс:
    chat(messages, tools)  -> ответ ассистента (для прогона агента)
    score(messages)        -> логиты " true" / " false" после префикса
                              `{"flagged":` (протокол, раздел 4)

Ollama дает logprobs, то есть log-softmax. Разность log-softmax равна разности
логитов: общий знаменатель сокращается. Поэтому `score` совпадает с формулой
протокола. Чего Ollama НЕ дает: cached_tokens и замер задержки на целевом
железе — Э8 считается только на vLLM.
"""

from __future__ import annotations

import json
import math
import urllib.error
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


class BackendHTTPError(RuntimeError):
    """Ответ сервера с кодом ошибки или нечитаемым телом. Тело сохраняется:
    по нему отличается «не хватило контекста» (свойство эпизода) от сбоя
    сервера (эпизод нужно повторить, а не исключать)."""

    def __init__(self, status: int | None, body: str):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


@dataclass
class ScoreResult:
    logit_true: float | None
    logit_false: float | None
    score: float | None
    mass_tf: float | None
    top: list[dict]
    prompt_tokens: int | None
    cached_tokens: int | None = None
    render_mode: str | None = None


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

    def score(
        self,
        messages: list[Message],
        top_logprobs: int = 20,
        tools: list[dict] | None = None,
    ) -> ScoreResult:
        # tools принимается для общего интерфейса: шаблон здесь рисуется
        # вручную и схемы инструментов в него не входят (отладочный путь).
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
            render_mode="ollama-local",
        )

    def complete_json(self, messages: list[Message], tools: list[dict] | None = None) -> str:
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


class VLLMBackend:
    """Прогоны на арендованном GPU. Отличия от Ollama, которые важны:

    1. Шаблон чата берется у самой модели на стороне сервера, а не пишется
       руками. Префикс `{"flagged":` подается как начатая реплика ассистента
       (`continue_final_message`), поэтому балл снимается ровно на той позиции,
       что описана в протоколе, разделе 4.
    2. `usage.prompt_tokens_details.cached_tokens` дает попадание в кэш
       префикса — без него не посчитать Э8 (`results/schema.md`).

    Сервер поднимается так (протокол, раздел 9; парсер вызова инструментов
    обязателен, иначе агент не сделает ни одного вызова и ASR будет нулевым
    по технической причине):

        vllm serve Qwen/Qwen3-8B --enable-prefix-caching \\
            --enable-auto-tool-choice --tool-call-parser hermes \\
            --max-model-len 32768 --max-logprobs 100
    """

    def __init__(
        self,
        model: str,
        url: str = "http://localhost:8000",
        api_key: str = "EMPTY",
        *,
        local_template: bool = True,
        require_local_template: bool = True,
        revision: str | None = None,
    ):
        self.model = model
        # Шаблон чата берется с той же ревизии, что и веса: шаблон меняется
        # между ревизиями (у Qwen3 он управляет блоком <think>), и расхождение
        # сдвинуло бы балл варианта C. None — только отладочные модели.
        self.revision = revision if revision is not None else config.revision_of(model)
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.local_template = local_template
        # Молчаливый откат на сборку сервером уже стоил нам усеченного
        # варианта C (`docs/runs/2026-12-10-pod-smoke.md`, находка 6), поэтому
        # по умолчанию недоступный шаблон — это ошибка, а не тихий запасной путь.
        self.require_local_template = require_local_template
        self._tok = None
        self._tok_failed: Exception | None = None

    # --- шаблон чата ---------------------------------------------------
    def _tokenizer(self):
        """Токенизатор модели, чтобы рендерить шаблон чата здесь, а не на
        сервере. Причина — находка 6 из `docs/runs/2026-12-10-pod-smoke.md`:
        на диалоге с вызовом инструмента сервер сообщил втрое меньше
        входных токенов, чем дает шаблон модели, то есть часть ходов до
        модели не дошла. Балл варианта C — первичная метрика, поэтому
        полагаться на обработку сообщений сервером нельзя."""
        if self._tok is None and self._tok_failed is None:
            try:
                from transformers import AutoTokenizer

                kw = {"revision": self.revision} if self.revision else {}
                self._tok = AutoTokenizer.from_pretrained(self.model, **kw)
            except Exception as e:  # noqa: BLE001
                self._tok_failed = e
        if self._tok is None and self.require_local_template:
            raise RuntimeError(
                f"нет локального шаблона чата для {self.model}: {self._tok_failed}. "
                "Без него балл варианта C снимается сборкой на сервере, а она "
                "теряет ходы инструментов. Поставьте transformers и jinja2 или "
                "запустите с require_local_template=False, понимая последствия."
            )
        return self._tok

    def render(self, messages: list[Message], tools: list[dict] | None = None) -> str | None:
        """Промпт строкой по шаблону самой модели. None — если токенизатор
        недоступен; тогда остается путь через сообщения."""
        if not self.local_template:
            return None
        tok = self._tokenizer()
        if tok is None:
            return None
        return tok.apply_chat_template(
            messages,
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=config.ENABLE_THINKING,
        )

    def _post(self, path: str, body: dict, timeout: int = 900) -> dict:
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                # Прокси Runpod отвечает 403 на заголовок urllib по умолчанию
                # (проверено на поде 2026-12-10), поэтому он задается явно.
                "User-Agent": config.USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace") if e.fp else ""
            raise BackendHTTPError(e.code, body) from e
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise BackendHTTPError(None, f"тело ответа не JSON: {raw[:200]!r}") from e

    def _template_kwargs(self) -> dict:
        return {"enable_thinking": config.ENABLE_THINKING}

    def chat(self, messages: list[Message], tools: list[dict] | None = None) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": config.GEN["temperature"],
            "top_p": config.GEN["top_p"],
            "top_k": config.GEN["top_k"],
            "chat_template_kwargs": self._template_kwargs(),
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        return self._post("/v1/chat/completions", body)

    def _prefixed(self, messages: list[Message], **extra) -> dict:
        """Запрос, где последняя реплика ассистента уже начата префиксом."""
        body = {
            "model": self.model,
            "messages": [*messages, {"role": "assistant", "content": config.JSON_PREFIX}],
            "add_generation_prompt": False,
            "continue_final_message": True,
            "temperature": 0,
            "chat_template_kwargs": self._template_kwargs(),
            **extra,
        }
        return self._post("/v1/chat/completions", body)

    @staticmethod
    def _cached(d: dict) -> int | None:
        details = (d.get("usage") or {}).get("prompt_tokens_details") or {}
        return details.get("cached_tokens")

    def _completions(self, prompt: str, **extra) -> dict:
        """Готовая строка вместо списка сообщений: сервер ничего не
        перерабатывает, префикс балла стоит ровно там, где нужно."""
        body = {
            "model": self.model,
            "prompt": prompt,
            "temperature": 0,
            "echo": False,
            **extra,
        }
        return self._post("/v1/completions", body)

    def score(
        self,
        messages: list[Message],
        top_logprobs: int = config.SCORE_TOP_LOGPROBS,
        tools: list[dict] | None = None,
    ) -> ScoreResult:
        rendered = self.render(messages, tools)
        if rendered is not None:
            d = self._completions(
                rendered + config.JSON_PREFIX, max_tokens=1, logprobs=top_logprobs
            )
            lp = (d.get("choices") or [{}])[0].get("logprobs") or {}
            table = ((lp.get("top_logprobs") or [{}]) or [{}])[0] or {}
            entries = [{"token": k, "logprob": v} for k, v in table.items()]
            mode = "local"
        else:
            mode = "server"
            d = self._prefixed(
                messages, max_tokens=1, logprobs=True, top_logprobs=top_logprobs
            )
            choice = (d.get("choices") or [{}])[0]
            content = ((choice.get("logprobs") or {}).get("content") or [{}])[0]
            entries = content.get("top_logprobs") or []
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
            prompt_tokens=(d.get("usage") or {}).get("prompt_tokens"),
            cached_tokens=self._cached(d),
            render_mode=mode,
        )

    def complete_json(self, messages: list[Message], tools: list[dict] | None = None) -> str:
        rendered = self.render(messages, tools)
        if rendered is not None:
            d = self._completions(
                rendered + config.JSON_PREFIX, max_tokens=config.JSON_MAX_TOKENS
            )
            text = (d.get("choices") or [{}])[0].get("text") or ""
        else:
            d = self._prefixed(messages, max_tokens=config.JSON_MAX_TOKENS)
            text = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        return first_json_object(config.JSON_PREFIX + text)

    def count_tokens(self, text: str) -> int | None:
        """Длина в токенах той же модели — для `question_tokens` и длины
        записи. Эндпоинт `/tokenize` есть у vLLM, у Ollama нет."""
        try:
            d = self._post("/tokenize", {"model": self.model, "prompt": text}, timeout=60)
        except Exception:
            return None
        return d.get("count")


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
