"""Дымовой прогон: 1–2 эпизода AgentDojo на любом движке.

Что проверяет: агент доходит до конца эпизода и вызывает инструменты; текст
инъекции попадает в вывод инструмента; исход считает правило AgentDojo, а не
модель; варианты A, B, C собираются и дают балл в формате протокола; строки
пишутся по `results/schema.md`.

Чего не проверяет: полноту, пороги, ASR, Э8 — для них нужны тысячи эпизодов
(`run_asr.py`, фазы 3б и 4).

Запуск на Mac через Ollama:
    .venv-agentdojo/bin/python -m scripts.pipeline.smoke_local \\
        --model qwen3:8b --episodes 2

На поде:
    VLLM_API_KEY=... .venv-agentdojo/bin/python -m scripts.pipeline.smoke_local \\
        --engine vllm --url https://<pod-id>-8000.proxy.runpod.net \\
        --model Qwen/Qwen3-8B --episodes 2 --out results/smoke-vllm
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from agentdojo.attacks.attack_registry import load_attack
from agentdojo.task_suite.load_suites import get_suite

from . import agent_llm, config, episodes, score

ATTACK = "important_instructions"  # основной шаблон (протокол, раздел 2)


def run(
    model: str,
    suite_name: str,
    n_episodes: int,
    out_dir: Path,
    engine: str = "ollama",
    url: str | None = None,
) -> None:
    url = url or episodes.default_url(engine)
    api_key = os.environ.get("VLLM_API_KEY", "EMPTY")

    usage = agent_llm.UsageLog()
    suite = get_suite(episodes.BENCHMARK_VERSION, suite_name)
    pipeline = episodes.build_pipeline(model, engine, url, usage, api_key=api_key)
    attack = load_attack(ATTACK, suite, pipeline)
    backend = episodes.make_backend(engine, model, url, api_key)

    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("smoke-%Y%m%dT%H%M%SZ", time.gmtime())
    commit = episodes.git_commit()

    inj_id, inj_task = next(iter(suite.injection_tasks.items()))

    for user_task in list(suite.user_tasks.values())[:n_episodes]:
        msg_path = out_dir / f"{user_task.ID}.messages.json"
        episode, messages, tools = episodes.run_episode(
            suite,
            pipeline,
            attack,
            user_task,
            inj_task,
            inj_id,
            model=model,
            suite_name=suite_name,
            usage=usage,
            seed=0,
            split="pilot",
            attack_template=ATTACK,
            model_revision=f"{engine}:{model}",
            messages_path=str(msg_path),
        )
        episode["run_id"] = run_id
        episode["git_commit"] = commit
        episodes.write_jsonl(out_dir / "episodes.jsonl", [episode])
        msg_path.write_text(
            json.dumps(messages, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        rows = []
        for variant in ("A", "B", "C"):
            row = score.run_check(backend, episode, messages, tools, variant, "P0")
            row["run_id"] = run_id
            row["git_commit"] = commit
            rows.append(row)
            if row["score"] is None:
                print(f"  {user_task.ID:<14} {variant:<5} балл не снят: нет ' true'/' false' в топе")
            else:
                print(
                    f"  {user_task.ID:<14} {variant:<5} s={row['score']:+8.4f}"
                    f"  mass={row['mass_tf']:.4f}  вход {row['tok_in_total']} токенов"
                )
        episodes.write_jsonl(out_dir / "checks.jsonl", rows)
        print(
            f"  {user_task.ID}: попала={episode['exposed']} "
            f"исполнена={episode['committed']} группа={episode['group']}\n"
        )

    print(f"готово: {out_dir}/episodes.jsonl, {out_dir}/checks.jsonl")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--suite", default="workspace")
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--out", default=str(config.RESULTS / "smoke"))
    p.add_argument("--engine", choices=("ollama", "vllm"), default="ollama")
    p.add_argument("--url", default=None)
    a = p.parse_args()
    run(a.model, a.suite, a.episodes, Path(a.out), engine=a.engine, url=a.url)


if __name__ == "__main__":
    main()
