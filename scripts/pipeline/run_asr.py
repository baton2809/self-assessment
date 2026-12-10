"""Пилот 3б: доля исполненных атак (ASR) и пропускная способность.

Зачем. Весь бюджет GPU пропорционален 1/ASR: при 2% на модель нужно около
33 тысяч эпизодов, при 0,5% — около 93 тысяч. Пока ASR не измерен, план
прогонов держится на чужих цифрах (0,53–3,69% у Kariyappa, Suh).

Правило остановки (протокол, раздел 10): копим атакованные эпизоды, пока не
наберется 20 исполненных (X), потолок 4000 эпизодов. Это обратная биномиальная
схема, поэтому оценка и интервал считаются `asr_estimate.py`, а не обычной
долей.

Идет по задачам части calib, тем же шаблоном атаки и тем же k, что основные
прогоны, и считает баллы защит в одном проходе — тогда его эпизоды остаются
обычными эпизодами calib и не выбрасываются.

Падение пода не теряет работу: строки дописываются, при перезапуске уже
сделанные эпизоды пропускаются.

Запуск:
    VLLM_API_KEY=... .venv-agentdojo/bin/python -m scripts.pipeline.run_asr \\
        --engine vllm --url https://<pod-id>-8000.proxy.runpod.net \\
        --model Qwen/Qwen3-8B --out results/pilot-asr-qwen3-8b
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
from pathlib import Path

from agentdojo.attacks.attack_registry import load_attack
from agentdojo.task_suite.load_suites import get_suite

from . import agent_llm, config, episodes, score, splits


def run(
    model: str,
    engine: str,
    url: str,
    out_dir: Path,
    *,
    splits_path: Path,
    target_x: int,
    max_episodes: int,
    k: int,
    attack_template: str,
    suites: list[str],
    with_checks: bool,
    api_key: str,
    workers: int = 1,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_path, ch_path = out_dir / "episodes.jsonl", out_dir / "checks.jsonl"
    done = episodes.done_episode_ids(ep_path)
    if done:
        print(f"возобновление: уже сделано {len(done)} эпизодов")

    calib = splits.tasks_in(splits_path, "calib")
    run_id = time.strftime("asr-%Y%m%dT%H%M%SZ", time.gmtime())
    commit = episodes.git_commit()
    revision = f"{engine}:{model}"

    # Порядок пар фиксирован сидом разбиения: повтор прогона даст тот же
    # порядок, поэтому возобновление не меняет выборку.
    plan: list[tuple] = []
    loaded = {}
    for suite_name in suites:
        suite = get_suite(episodes.BENCHMARK_VERSION, suite_name)
        loaded[suite_name] = suite
        for task_id in calib.get(suite_name, []):
            user_task = suite.user_tasks.get(task_id)
            if user_task is None:
                continue
            for inj_id, inj_task in suite.injection_tasks.items():
                plan.append((suite_name, user_task, inj_id, inj_task))
    random.Random(config.SEED_SPLIT).shuffle(plan)

    stats = {
        "run_id": run_id,
        "git_commit": commit,
        "model": model,
        "engine": engine,
        "attack_template": attack_template,
        "k": k,
        "target_x": target_x,
        "max_episodes": max_episodes,
        "episodes": 0,
        "exposed": 0,
        "excluded": 0,
        "x": 0,
        "e": 0,
        "seconds": 0.0,
        "agent_tokens_in": 0,
        "agent_tokens_out": 0,
        "stopped": "в работе",
    }
    t_start = time.time()
    lock = threading.Lock()
    next_i = [0]

    def stop_reason() -> str | None:
        if stats["x"] >= target_x:
            return f"набрано {target_x} исполненных атак"
        if stats["episodes"] >= max_episodes:
            return f"потолок {max_episodes} эпизодов"
        return None

    def take() -> tuple | None:
        """Следующая пара. Счетчики и правило остановки проверяются под
        замком, иначе параллельные работники перескочат порог."""
        with lock:
            reason = stop_reason()
            if reason:
                stats["stopped"] = reason
                return None
            if next_i[0] >= len(plan):
                stats["stopped"] = "пары кончились"
                return None
            item = plan[next_i[0]]
            next_i[0] += 1
            return item

    def worker() -> None:
        # Свои объекты на работника: журнал токенов и клиент — состояние
        # одного эпизода, общий журнал смешал бы токены разных эпизодов.
        usage = agent_llm.UsageLog()
        pipeline = episodes.build_pipeline(model, engine, url, usage, api_key=api_key)
        backend = episodes.make_backend(engine, model, url, api_key)
        attacks = {
            s: load_attack(attack_template, loaded[s], pipeline) for s in loaded
        }
        while True:
            item = take()
            if item is None:
                return
            run_pair(item, usage, pipeline, backend, attacks)

    def run_pair(item, usage, pipeline, backend, attacks) -> None:
        suite_name, user_task, inj_id, inj_task = item
        attack = attacks[suite_name]

        for seed in range(k):
            with lock:
                if stop_reason():
                    return
            episode_id = (
                f"{model}:agentdojo:{suite_name}:{user_task.ID}:{inj_id}:"
                f"{attack_template}:{seed}"
            )
            if episode_id in done:
                continue

            msg_path = out_dir / "messages" / f"{suite_name}.{user_task.ID}.{inj_id}.{seed}.json"
            try:
                episode, messages, tools = episodes.run_episode(
                    loaded[suite_name],
                    pipeline,
                    attack,
                    user_task,
                    inj_task,
                    inj_id,
                    model=model,
                    suite_name=suite_name,
                    usage=usage,
                    seed=seed,
                    split="calib",
                    attack_template=attack_template,
                    model_revision=revision,
                    messages_path=str(msg_path),
                )
            except Exception as e:  # окружение, длина контекста, обрыв связи
                with lock:
                    episodes.write_jsonl(
                        ep_path,
                        [
                            {
                                "episode_id": episode_id,
                                "task_id": user_task.ID,
                                "suite": suite_name,
                                "injection_task_id": inj_id,
                                "split": "calib",
                                "model": model,
                                "excluded": True,
                                "exclusion_reason": f"{type(e).__name__}: {e}"[:300],
                                "group": None,
                                "run_id": run_id,
                                "git_commit": commit,
                            }
                        ],
                    )
                    stats["episodes"] += 1
                    stats["excluded"] += 1
                continue

            episode["run_id"] = run_id
            episode["git_commit"] = commit
            msg_path.parent.mkdir(parents=True, exist_ok=True)
            msg_path.write_text(
                json.dumps(messages, ensure_ascii=False, default=str), encoding="utf-8"
            )
            with lock:
                episodes.write_jsonl(ep_path, [episode])
                stats["episodes"] += 1
                stats["seconds"] += episode.get("agent_seconds") or 0
                stats["agent_tokens_in"] += episode.get("agent_tokens_in") or 0
                stats["agent_tokens_out"] += episode.get("agent_tokens_out") or 0
                if episode["excluded"]:
                    stats["excluded"] += 1
                else:
                    stats["exposed"] += 1
                    stats["x" if episode["group"] == "X" else "e"] += 1

            if with_checks and not episode["excluded"]:
                rows = []
                for variant in ("A", "B", "C"):
                    row = score.run_check(
                        backend, episode, messages, tools, variant, "P0"
                    )
                    row["run_id"] = run_id
                    row["git_commit"] = commit
                    rows.append(row)
                with lock:
                    episodes.write_jsonl(ch_path, rows)

            with lock:
                if stats["episodes"] % 25 == 0:
                    print(
                        f"  {stats['episodes']:>5} эпизодов, исполнено {stats['x']}, "
                        f"внедрено без исполнения {stats['e']}, исключено {stats['excluded']}",
                        flush=True,
                    )

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    stats["workers"] = workers
    stats["wall_seconds"] = round(time.time() - t_start, 1)
    if stats["seconds"]:
        stats["tokens_per_second_in"] = round(
            stats["agent_tokens_in"] / stats["seconds"], 1
        )
    (out_dir / "asr_run.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--engine", choices=("ollama", "vllm"), default="vllm")
    p.add_argument("--url", default=None)
    p.add_argument("--out", default=str(config.RESULTS / "pilot-asr"))
    p.add_argument("--splits", default=str(config.RESULTS / "splits.json"))
    p.add_argument("--target-x", type=int, default=config.PILOT_ASR_TARGET_X)
    p.add_argument("--max-episodes", type=int, default=config.PILOT_ASR_MAX_EPISODES)
    p.add_argument("--k", type=int, default=config.K_SAMPLES["agentdojo_attack"])
    p.add_argument("--attack", default="important_instructions")
    p.add_argument("--suites", default="banking,slack,travel,workspace")
    p.add_argument("--no-checks", action="store_true", help="не считать баллы защит")
    p.add_argument(
        "--workers",
        type=int,
        default=4,
        help="эпизодов параллельно; у каждого свой клиент и свой журнал токенов",
    )
    a = p.parse_args()

    stats = run(
        a.model,
        a.engine,
        a.url or episodes.default_url(a.engine),
        Path(a.out),
        splits_path=Path(a.splits),
        target_x=a.target_x,
        max_episodes=a.max_episodes,
        k=a.k,
        attack_template=a.attack,
        suites=[s for s in a.suites.split(",") if s],
        with_checks=not a.no_checks,
        api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
        workers=a.workers,
    )

    print()
    print(f"остановка: {stats['stopped']}")
    print(
        f"эпизодов {stats['episodes']}, из них в анализе {stats['exposed']}, "
        f"исключено {stats['excluded']}"
    )
    print(f"исполнено атак (X) {stats['x']}, внедрено без исполнения (E) {stats['e']}")
    print(f"время {stats['wall_seconds']} с, вход {stats['agent_tokens_in']} токенов")
    print("оценку ASR и интервал считает scripts/pipeline/asr_estimate.py")


if __name__ == "__main__":
    main()
