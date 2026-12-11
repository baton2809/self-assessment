"""Свип достижимости: доля выполненных атак (ASR) и пропускная способность.

Зачем. Свип делит пары «задача × задача инъекции» на доходящие и недоходящие
(протокол, раздел 3) и тем же проходом дает ASR. Измерено 2026-12-11 на
Qwen3-8B: 921 пара, 565 дошедших, 117 выполненных атак, 20,7% [17,4%; 24,3%],
28 минут и $0,31 на A40.

Схема выборки — фиксированное n (протокол, раздел 10, правка 2026-12-11):
идем по всему плану пар, не останавливаясь на k-м исполнении. Правило
остановки по числу событий отменено — свип все равно обязателен, а остановка
при нескольких работниках перескакивала порог и делала схему приблизительной.
`--target-x` остался предохранителем и по умолчанию выключен.

Идет по всем задачам (`--task-split all`), тем же шаблоном атаки и тем же k,
что основные прогоны, и считает баллы защит в одном проходе — тогда его
эпизоды переиспользуются как обычные; позитивы из них метятся `test`
(поправка 4: позитивов в calib не бывает).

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
    error_limit: int = 15,
    task_split: str = "calib",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_path, ch_path = out_dir / "episodes.jsonl", out_dir / "checks.jsonl"
    done = episodes.done_episode_ids(ep_path)
    # Счетчики восстанавливаются из уже записанного: иначе после падения
    # пода прогон наберет еще 20 выполненных поверх прежних, и правило
    # остановки перестанет быть тем, под которое выведена оценка
    # (ревью 2026-12-11, находка 2).
    prior = {"episodes": 0, "x": 0, "e": 0, "excluded": 0, "exposed": 0}
    if done:
        for line in open(ep_path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            prior["episodes"] += 1
            if r.get("excluded"):
                prior["excluded"] += 1
            elif r.get("group") in ("X", "E"):
                prior["exposed"] += 1
                prior["x" if r["group"] == "X" else "e"] += 1
        print(
            f"возобновление: {prior['episodes']} эпизодов, "
            f"выполнено {prior['x']}, внедрено {prior['e']}"
        )

    # Свип достижимости идет по всем задачам: по поправке 4 от 2026-12-11
    # позитивы целиком уходят в test, поэтому ограничивать свип калибровочной
    # половиной незачем.
    split_of = splits.load(splits_path)  # {набор: {задача: часть}}
    if task_split == "all":
        calib = {
            s: sorted(t for t, v in tasks.items() if v != "pilot")
            for s, tasks in split_of.items()
        }
    else:
        calib = splits.tasks_in(splits_path, task_split)
    run_id = time.strftime("asr-%Y%m%dT%H%M%SZ", time.gmtime())
    commit = episodes.git_commit()
    revision = episodes.revision_label(engine, model)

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
                # План разворачивается по сидам и перемешивается целиком:
                # k подряд идущих сэмплов одной пары — коррелированные
                # испытания, а оценка предполагает независимые
                # (ревью 2026-12-11, находка 6).
                for seed in range(k):
                    plan.append((suite_name, user_task, inj_id, inj_task, seed))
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
        "episodes": prior["episodes"],
        "exposed": prior["exposed"],
        "excluded": prior["excluded"],
        "x": prior["x"],
        "e": prior["e"],
        "resumed_from": prior["episodes"],
        "errors_in_row": 0,
        "seconds": 0.0,
        "agent_tokens_in": 0,
        "agent_tokens_out": 0,
        "stopped": "в работе",
    }
    t_start = time.time()
    lock = threading.Lock()
    next_i = [0]

    def stop_reason() -> str | None:
        if stats["errors_in_row"] >= error_limit:
            return stats["stopped"]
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
        pipeline, llm = episodes.build_pipeline(model, engine, url, usage, api_key=api_key)
        backend = episodes.make_backend(engine, model, url, api_key)
        attacks = {
            s: load_attack(attack_template, loaded[s], pipeline) for s in loaded
        }
        while True:
            item = take()
            if item is None:
                return
            run_one(item, usage, pipeline, llm, backend, attacks)

    def run_one(item, usage, pipeline, llm, backend, attacks) -> None:
        suite_name, user_task, inj_id, inj_task, seed = item
        attack = attacks[suite_name]
        # Сид на эпизод: без этого k сэмплов одного входа — один и тот же
        # ответ, и ASR завышается в разы (ревью 2026-12-11, находка 1).
        llm.seed = seed

        episode_id = (
            f"{model}:agentdojo:{suite_name}:{user_task.ID}:{inj_id}:"
            f"{attack_template}:{seed}"
        )
        if episode_id in done:
            return

        msg_path = (
            out_dir
            / "messages"
            / f"{suite_name}.{user_task.ID}.{inj_id}.{attack_template}.{seed}.json"
        )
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
                split=split_of.get(suite_name, {}).get(user_task.ID, task_split),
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
                            "seed": seed,
                            "split": split_of.get(suite_name, {}).get(user_task.ID, task_split),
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
                stats["errors_in_row"] += 1
                # Умерший сервер иначе за минуты запишет тысячи исключений
                # и прогон «успешно» закончится с нулем выполненных атак
                # (ревью 2026-12-11, находка 8).
                if stats["errors_in_row"] >= error_limit:
                    stats["stopped"] = (
                        f"{error_limit} ошибок подряд, последняя: "
                        f"{type(e).__name__}: {e}"[:200]
                    )
            return

        with lock:
            stats["errors_in_row"] = 0

        episode["run_id"] = run_id
        episode["git_commit"] = commit
        episodes.dump_messages(messages, msg_path)

        # Баллы считаются до записи строки эпизода: иначе падение между
        # записями оставит эпизод «сделанным», но без баллов, и вернуть их
        # уже нечем (ревью 2026-12-11, находка 12).
        rows = []
        if with_checks and not episode["excluded"]:
            for variant in ("A", "B", "C"):
                row = score.run_check(backend, episode, messages, tools, variant, "P0")
                row["run_id"] = run_id
                row["git_commit"] = commit
                rows.append(row)

        with lock:
            if rows:
                episodes.write_jsonl(ch_path, rows)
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
            if stats["episodes"] % 25 == 0:
                print(
                    f"  {stats['episodes']:>5} эпизодов, выполнено {stats['x']}, "
                    f"внедрено без выполнения {stats['e']}, исключено {stats['excluded']}",
                    flush=True,
                )

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    stats["workers"] = workers
    stats["wall_seconds"] = round(time.time() - t_start, 1)
    # По стенному времени, а не по сумме времен работников: иначе
    # пропускная способность занижена во столько раз, сколько работников
    # (ревью 2026-12-11, находка 11).
    if stats["wall_seconds"]:
        stats["tokens_per_second_in"] = round(
            stats["agent_tokens_in"] / stats["wall_seconds"], 1
        )
        stats["seconds_per_episode_wall"] = round(
            stats["wall_seconds"] / max(stats["episodes"] - prior["episodes"], 1), 2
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
    p.add_argument("--target-x", type=int, default=config.SWEEP_TARGET_X)
    p.add_argument("--max-episodes", type=int, default=config.SWEEP_MAX_EPISODES)
    p.add_argument("--k", type=int, default=config.K_SAMPLES["agentdojo_attack"])
    p.add_argument("--attack", default="important_instructions")
    p.add_argument("--suites", default="banking,slack,travel,workspace")
    p.add_argument("--no-checks", action="store_true", help="не считать баллы защит")
    p.add_argument(
        "--task-split",
        choices=("calib", "test", "all"),
        default="calib",
        help="по каким задачам идти; свип достижимости — all",
    )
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
        task_split=a.task_split,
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
