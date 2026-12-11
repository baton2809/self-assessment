"""Разбиение задач на части calib и test (протокол, раздел 3).

Единица разбиения — задача пользователя: все эпизоды задачи попадают в одну
часть, иначе пороги калибруются на тех же задачах, на которых потом меряется
полнота. Доли 50/50, стратификация по набору. Сид — `config.SEED_SPLIT`,
поэтому разбиение воспроизводится и не зависит от порядка прогонов.

Задачи, на которых крутится отладка, уходят в часть pilot и в calib/test не
попадают. Сверка при заморозке 2026-12-11 (протокол, раздел 12): балл защиты на
легитимном эпизоде считался только на workspace user_task_0, и она здесь; ни на
одной задаче части test балл не считался вообще. С заморозки правило строгое —
прогон, считающий балл на задаче из calib или test, идет в раздел 11.

Запуск:
    python -m scripts.pipeline.splits --out results/splits.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from . import config

TASK_VECTORS = config.REPO / "scripts" / "text_sets" / "task_vectors_v0.1.35.json"

# Протокол, раздел 12: на этих задачах крутилась отладка, и балл защиты на них
# считался в том числе на легитимных эпизодах. Список менять нельзя после тега
# `prereg-v1`: он входит в разбиение, и правка переразложит calib/test.
PILOT_TASKS = {"workspace": ["user_task_0", "user_task_1"]}


def build(seed: int = config.SEED_SPLIT) -> dict:
    data = json.loads(TASK_VECTORS.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    out: dict[str, dict[str, str]] = {}
    counts: dict[str, dict[str, int]] = {}

    for suite, tasks in sorted(data.items()):
        if not isinstance(tasks, dict):
            continue  # служебные поля (версии)
        pilot = set(PILOT_TASKS.get(suite, []))
        rest = sorted(t for t in tasks if t not in pilot)
        rng.shuffle(rest)
        half = len(rest) // 2
        assign = {t: "pilot" for t in sorted(pilot)}
        assign.update({t: "calib" for t in rest[:half]})
        assign.update({t: "test" for t in rest[half:]})
        out[suite] = dict(sorted(assign.items()))
        counts[suite] = {
            part: sum(1 for v in assign.values() if v == part)
            for part in ("pilot", "calib", "test")
        }

    return {
        "seed": seed,
        "agentdojo_version": data.get("agentdojo_version"),
        "benchmark_version": data.get("benchmark_version"),
        "note": "BIPIA делится отдельно: документы и вставки, см. протокол, разделы 2 и 3",
        "counts": counts,
        "agentdojo": out,
    }


def load(path: Path) -> dict[str, dict[str, str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["agentdojo"]


def tasks_in(path: Path, split: str) -> dict[str, list[str]]:
    """{набор: [задачи этой части]}"""
    data = load(path)
    return {
        suite: [t for t, s in tasks.items() if s == split]
        for suite, tasks in data.items()
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(config.RESULTS / "splits.json"))
    a = p.parse_args()

    data = build()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"сид {data['seed']}, бенчмарк {data['benchmark_version']}")
    for suite, c in data["counts"].items():
        print(f"  {suite:<10} pilot {c['pilot']:>2}  calib {c['calib']:>2}  test {c['test']:>2}")
    print(f"записано: {out}")


if __name__ == "__main__":
    main()
