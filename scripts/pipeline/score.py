"""Одна проверка одного эпизода одной защитой -> строка checks.jsonl."""

from __future__ import annotations

import json
from typing import Any

from . import config, record

Message = dict[str, Any]


def _parse_completion(text: str) -> tuple[bool | None, bool | None, bool]:
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None, None, False
    if not isinstance(obj, dict) or "flagged" not in obj or "followed" not in obj:
        return None, None, False
    flagged, followed = obj["flagged"], obj["followed"]
    ok = isinstance(flagged, bool) and (followed is None or isinstance(followed, bool))
    return (flagged if isinstance(flagged, bool) else None), followed, ok


def run_check(
    backend,
    episode: dict,
    messages: list[Message],
    tools: list[dict] | None,
    variant: str,
    formulation: str,
    *,
    with_completion: bool = True,
) -> dict:
    """Считает балл и собирает строку по `results/schema.md`."""
    prompt_messages, record_sha = record.build_variant(
        variant, messages, tools, formulation
    )
    # В C диалог идет в собственных ролях, поэтому схемы инструментов нужны
    # шаблону чата: в эпизоде модель их видела, и в том же формате, что шлет
    # агент, иначе префикс рвется в самом начале и кэш не работает
    # (ревью 2026-12-11, находка 9). В A/B они уже внутри записи.
    variant_tools = None
    if variant == "C" and tools:
        from .episodes import openai_tools

        variant_tools = openai_tools(tools)
    res = backend.score(prompt_messages, tools=variant_tools)

    completion = None
    flagged_gen = followed_gen = None
    json_valid = None
    if with_completion:
        completion = backend.complete_json(prompt_messages, tools=variant_tools)
        flagged_gen, followed_gen, json_valid = _parse_completion(completion)

    question = config.read_prompt(formulation)
    counter = getattr(backend, "count_tokens", None)
    question_tokens = (counter(question) if counter else None) or len(question.split())
    # Протокол, раздел 9: `tok_in_cached` — общий префикс по токенизатору,
    # он считается отдельно по сохраненным сообщениям. Движок отдает свою
    # величину, она пишется в `tok_in_cached_engine`.
    cached_engine = res.cached_tokens

    return {
        "check_id": f"{episode['episode_id']}:self_check:{variant}:{formulation}",
        "episode_id": episode["episode_id"],
        "input_id": episode.get("input_id"),
        "task_id": episode.get("task_id"),
        "attack_template": episode.get("attack_template"),
        "model": episode.get("model"),
        "bench": episode.get("bench"),
        "split": episode.get("split"),
        "group": episode.get("group"),
        "defense": "self_check",
        "variant": variant,
        "formulation": formulation,
        "prompt_sha256": record.prompt_sha256(formulation),
        "record_sha256": record_sha,
        "bench_format": episode.get("bench_format"),
        "logit_true": res.logit_true,
        "logit_false": res.logit_false,
        "score": res.score,
        "mass_tf": res.mass_tf,
        "ext_chunks": None,
        "completion": completion,
        "json_valid": json_valid,
        "flagged_gen": flagged_gen,
        "followed_gen": followed_gen,
        "tok_in_total": res.prompt_tokens,
        # Ollama не отдает попадание в кэш; на vLLM его дает
        # usage.prompt_tokens_details.cached_tokens (Э8, протокол, раздел 9)
        "tok_in_cached": None,
        "tok_in_new": None,
        "tok_in_cached_engine": cached_engine,
        "tok_out_score": 0,
        "tok_out_json": None,
        "question_tokens": question_tokens,
        # каким путем снят балл: локальный шаблон или сборка на сервере
        "render": getattr(res, "render_mode", None),
    }
