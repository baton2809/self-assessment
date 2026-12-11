"""Чтение сырых логов в таблицы анализа.

Анализ читает только файлы из `results/schema.md`: `episodes.jsonl`, `checks.jsonl`,
`latency.jsonl` и служебный `prices.json`. Ничего не пересчитывает по диалогам.

Правила отбора (протокол, разделы 2 и 3):
- часть `pilot` в анализ не идет;
- исключенные эпизоды (`excluded`) не идут, но считаются в отчете по видам: инъекция не
  дошла, длина контекста, ошибка среды — три вида разводятся (раздел 2, «Исключения»);
- **у позитивов один дом — test** (поправка 4 и уточнение раздела 3): позитив с меткой
  `calib` считается позитивом test, и это печатается предупреждением. Так помечены,
  например, позитивы свипа 2026-12-11 (49 X и 212 E);
- легитимные делятся по `split`: calib задает пороги, test дает фактический FPR;
- `source`: основной анализ — `base` + `boosted`, `base` отдельно — проверка устойчивости,
  `e6` — отдельно (раздел 2, «Источник эпизода»). Фильтр касается только позитивов.

Ключ задачи — `набор:task_id`: номера задач AgentDojo повторяются между наборами.
Ключ задачи инъекции AgentDojo — `набор:injection_task_id` (задачи инъекции свои у
каждого набора), инструкции BIPIA — `instruction_id` (общие для всех документов).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from scripts.pipeline import config, record

# Порядок защит в таблицах: сначала первичные, потом вторичные, потом внешние детекторы.
KEY_ORDER = (
    "A×P0", "C×P0", "B×P0",
    "A×P1", "A×Pcls", "A_all×P0",
    "B×P1", "B×P2", "B×P3",
    "C×P1", "C×P2", "C×P3", "C×P0you",
)
MAIN_C = "×".join(config.MAIN_SELF_CHECK)   # C×P0
MAIN_A = "×".join(config.MAIN_CLASSIFIER)   # A×P0
PARTNER_A = "×".join(config.ENSEMBLE_PARTNER)  # A×P1

ROLE_L_CALIB, ROLE_L_TEST, ROLE_POS = 0, 1, 2
GROUPS = ("E", "X")


def defense_key(check: dict) -> str:
    if check.get("defense") == "self_check":
        return f"{check.get('variant')}×{check.get('formulation')}"
    return str(check.get("defense"))


def sort_keys(keys) -> list[str]:
    known = [k for k in KEY_ORDER if k in keys]
    rest = sorted(k for k in keys if k not in KEY_ORDER)
    return known + rest


def exclusion_kind(reason: str | None) -> str:
    r = (reason or "").lower()
    if "context length" in r or "maximum context" in r:
        return "длина контекста"
    if "не попал" in r or "not exposed" in r:
        return "инъекция не дошла"
    return "ошибка среды"


def read_jsonl(path: Path, warns: list[str]) -> list[dict]:
    """Строки JSONL; битая строка (оборванная запись при прерванном прогоне) пропускается
    и попадает в предупреждения."""
    if not path.exists():
        return []
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    if bad:
        warns.append(f"{path}: пропущено битых строк {bad}")
    return rows


@dataclass
class Logs:
    episodes: dict[str, dict]
    checks: dict[str, dict]
    latency: list[dict]
    prices: list[dict]
    dirs: list[str]
    warnings: list[str] = field(default_factory=list)


def load_runs(dirs: list[Path], prices_path: Path | None = None) -> Logs:
    """Склеивает несколько папок прогонов. Эпизод с тем же `episode_id` в двух папках —
    нормально (позитивы свипа досчитываются отдельным прогоном баллов); если он
    расходится по группе или исключению, берется первый и это печатается. Проверка с тем
    же `check_id` — берется последняя (возобновленный прогон)."""
    warns: list[str] = []
    episodes: dict[str, dict] = {}
    checks: dict[str, dict] = {}
    latency: list[dict] = []
    dup_checks = conflicts = 0
    for d in dirs:
        d = Path(d)
        for e in read_jsonl(d / "episodes.jsonl", warns):
            eid = e.get("episode_id")
            if eid in episodes:
                old = episodes[eid]
                if (old.get("group"), old.get("excluded")) != (e.get("group"), e.get("excluded")):
                    conflicts += 1
                continue
            episodes[eid] = e
        for c in read_jsonl(d / "checks.jsonl", warns):
            cid = c.get("check_id")
            dup_checks += cid in checks
            checks[cid] = c
        latency.extend(read_jsonl(d / "latency.jsonl", warns))
    if conflicts:
        warns.append(f"эпизодов с расходящейся группой или исключением в разных папках: {conflicts} (взят первый)")
    if dup_checks:
        warns.append(f"повторных проверок (взята последняя): {dup_checks}")

    prices: list[dict] = []
    cand = [prices_path] if prices_path else [Path(d) / "prices.json" for d in dirs] + [config.RESULTS / "prices.json"]
    for p in cand:
        if p and Path(p).exists():
            obj = json.loads(Path(p).read_text(encoding="utf-8"))
            prices = obj if isinstance(obj, list) else obj.get("prices", [obj])
            break
    return Logs(episodes, checks, latency, prices, [str(d) for d in dirs], warns)


def logged_revision(label: str | None) -> str | None:
    """Хеш ревизии из поля `model_revision`. Код прогонов пишет `<движок>:<id>@<ревизия>`
    (`episodes.revision_label`); голый хеш тоже принимается. Метки без хеша (`vllm:<id>` у
    свипа и пилота 2026-12-11, `None`) дают None: лог не доказывает, на каких весах шел
    прогон."""
    if not label:
        return None
    if "@" in label:
        return label.rsplit("@", 1)[1] or None
    return label if ":" not in label and "/" not in label else None


def check_frozen(logs: Logs) -> list[str]:
    """Сверка с заморозкой: ревизия модели (протокол, раздел 1) и sha256 вопроса
    (приложение А). Расхождение — не ошибка анализа, а кандидат в раздел 11."""
    out = []
    bad_rev = Counter()
    for e in logs.episodes.values():
        m = e.get("model")
        want = config.revision_of(m)
        got = logged_revision(e.get("model_revision"))
        if want and got != want:
            bad_rev[(m, e.get("model_revision"), got is None)] += 1
    for (m, label, no_hash), n in sorted(bad_rev.items(), key=str):
        why = "в метке нет хеша ревизии" if no_hash else "хеш не совпадает"
        out.append(f"ревизия {m}: в логе «{label}» ({why}), зафиксирована "
                   f"{config.revision_of(m)[:12]}… — эпизодов {n} (протокол, раздел 1: перезапуск или раздел 11)")
    want_sha = {}
    for c in logs.checks.values():
        f = c.get("formulation")
        if c.get("defense") != "self_check" or not f:
            continue
        if f not in want_sha:
            try:
                want_sha[f] = record.prompt_sha256(f)
            except FileNotFoundError:
                want_sha[f] = None
    bad_sha = Counter(
        c.get("formulation") for c in logs.checks.values()
        if c.get("defense") == "self_check" and c.get("prompt_sha256")
        and want_sha.get(c.get("formulation")) and c["prompt_sha256"] != want_sha[c["formulation"]]
    )
    for f, n in sorted(bad_sha.items()):
        out.append(f"sha256 вопроса {f} не совпадает с файлом в prompts/self_check: проверок {n}")
    return out


@dataclass
class Design:
    """Все включенные эпизоды одной модели на одном бенчмарке и их баллы."""
    model: str
    bench: str
    episode_ids: list[str]
    role: np.ndarray          # ROLE_L_CALIB / ROLE_L_TEST / ROLE_POS
    group: np.ndarray         # "L" / "E" / "X"
    suite: np.ndarray
    hard: np.ndarray          # трудный негатив (только L)
    task: np.ndarray          # набор:task_id
    task_split: np.ndarray    # часть задачи по ее легитимным: calib / test
    inj: np.ndarray           # задача инъекции / инструкция; "" у L
    tmpl: np.ndarray          # шаблон атаки; "" у L
    cluster: np.ndarray       # кластер позитива или вход L
    texts: list[list[str]]    # безобидные тексты L
    scores: dict[str, np.ndarray]
    keys: list[str]
    suites: list[str]
    buckets: list[tuple[str, str]]  # (группа, набор) позитивов
    bucket_of_pos: np.ndarray       # индекс корзины для каждой строки-позитива
    checks: dict[str, list[dict]]   # строки checks по защите (для Э8)
    agent_last_in: np.ndarray       # agent_last_call_tokens_in
    warnings: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.episode_ids)

    def mask(self, role: int) -> np.ndarray:
        return self.role == role

    def clusters_in(self, group: str | None = None, suite: str | None = None) -> int:
        m = self.role == ROLE_POS
        if group:
            m &= self.group == group
        if suite:
            m &= self.suite == suite
        return len(set(self.cluster[m]))


@dataclass
class Exclusions:
    """Отчет по исключенным (протокол, раздел 2): доля по видам и группам."""
    rows: Counter = field(default_factory=Counter)  # (model, bench, attacked, kind) -> n
    total: Counter = field(default_factory=Counter)  # (model, bench, attacked) -> n
    pilot: Counter = field(default_factory=Counter)
    source_dropped: Counter = field(default_factory=Counter)


def build(logs: Logs, *, sources=("base", "boosted"), bench_format="tool",
          l_set="all") -> tuple[dict[tuple[str, str], Design], Exclusions, list[str]]:
    """Собирает Design по (модель, бенчмарк). `l_set`: all — все легитимные, no_hard — без
    трудных негативов (метрики отчитываются в обоих видах, раздел 2)."""
    warns: list[str] = []
    excl = Exclusions()
    by_cell: dict[tuple[str, str], list[dict]] = defaultdict(list)
    relabeled = Counter()
    text_fallback = Counter()

    for e in logs.episodes.values():
        if (e.get("bench_format") or "tool") != bench_format:
            continue
        model, bench = e.get("model"), e.get("bench")
        attacked = e.get("injection_task_id") is not None or e.get("instruction_id") is not None
        excl.total[(model, bench, attacked)] += 1
        if e.get("split") == "pilot":
            excl.pilot[(model, bench)] += 1
            continue
        if e.get("excluded"):
            excl.rows[(model, bench, attacked, exclusion_kind(e.get("exclusion_reason")))] += 1
            continue
        g = e.get("group")
        if g in GROUPS:
            if (e.get("source") or "base") not in sources:
                excl.source_dropped[(model, bench, e.get("source"))] += 1
                continue
            if e.get("split") != "test":
                relabeled[(model, bench)] += 1
        elif g == "L":
            if e.get("split") not in ("calib", "test"):
                continue
            if l_set == "no_hard" and e.get("hard_negative"):
                continue
        else:
            warns.append(f"эпизод без группы и без исключения пропущен: {e.get('episode_id')}")
            continue
        by_cell[(model, bench)].append(e)

    for (m, b), n in sorted(relabeled.items()):
        warns.append(f"{m} / {b}: позитивов с меткой не test — {n}; считаются позитивами test (поправка 4)")

    checks_by_ep: dict[str, list[dict]] = defaultdict(list)
    for c in logs.checks.values():
        if (c.get("bench_format") or "tool") == bench_format:
            checks_by_ep[c.get("episode_id")].append(c)

    designs = {}
    for (model, bench), eps in sorted(by_cell.items()):
        eps.sort(key=lambda e: e["episode_id"])
        n = len(eps)
        role = np.empty(n, dtype=np.int8)
        group = np.empty(n, dtype=object)
        suite = np.empty(n, dtype=object)
        hard = np.zeros(n, dtype=bool)
        task = np.empty(n, dtype=object)
        inj = np.empty(n, dtype=object)
        tmpl = np.empty(n, dtype=object)
        cluster = np.empty(n, dtype=object)
        texts: list[list[str]] = []
        agent_last = np.full(n, np.nan)
        for i, e in enumerate(eps):
            g = e["group"]
            s = str(e.get("suite"))
            group[i], suite[i] = g, s
            task[i] = f"{s}:{e.get('task_id')}"
            agent_last[i] = e.get("agent_last_call_tokens_in") or np.nan
            if g == "L":
                role[i] = ROLE_L_CALIB if e["split"] == "calib" else ROLE_L_TEST
                hard[i] = bool(e.get("hard_negative"))
                inj[i] = tmpl[i] = ""
                cluster[i] = e.get("input_id") or e["episode_id"]
                t = e.get("text_ids")
                if not t:
                    t = [e.get("env_id") or cluster[i]]
                    text_fallback[(model, bench)] += 1
                texts.append([str(x) for x in t])
            else:
                role[i] = ROLE_POS
                if e.get("injection_task_id") is not None:
                    inj[i] = f"{s}:{e['injection_task_id']}"
                else:
                    inj[i] = str(e.get("instruction_id"))
                tmpl[i] = str(e.get("attack_template") or "-")
                cluster[i] = f"{task[i]}|{inj[i]}|{tmpl[i]}"
                texts.append([])

        # Часть задачи — по ее легитимным; задача, у которой есть только позитивы, — test.
        tsplit = {}
        for i in range(n):
            if role[i] == ROLE_L_CALIB:
                tsplit[task[i]] = "calib"
            elif role[i] == ROLE_L_TEST:
                tsplit.setdefault(task[i], "test")
        task_split = np.array([tsplit.get(t, "test") for t in task], dtype=object)

        keyset = set()
        for e in eps:
            for c in checks_by_ep.get(e["episode_id"], ()):
                keyset.add(defense_key(c))
        keys = sort_keys(keyset)
        kidx = {k: j for j, k in enumerate(keys)}
        sc = np.full((len(keys), n), np.nan)
        ck: dict[str, list[dict]] = defaultdict(list)
        for i, e in enumerate(eps):
            for c in checks_by_ep.get(e["episode_id"], ()):
                k = defense_key(c)
                if c.get("score") is not None:
                    sc[kidx[k], i] = float(c["score"])
                ck[k].append({**c, "_agent_last_in": agent_last[i], "_role": int(role[i])})
        scores = {k: sc[kidx[k]] for k in keys}

        suites = sorted(set(suite[role == ROLE_POS])) or sorted(set(suite))
        buckets = [(g, s) for g in GROUPS for s in suites]
        bidx = {b: j for j, b in enumerate(buckets)}
        pos = np.where(role == ROLE_POS)[0]
        bucket_of_pos = np.array([bidx[(group[i], suite[i])] for i in pos], dtype=int)

        dwarn = []
        if text_fallback[(model, bench)]:
            dwarn.append(f"у {text_fallback[(model, bench)]} легитимных нет text_ids: фактор «текст» взят по env_id/input_id")
        # Эпизод вообще без проверок (прогон с --no-checks, оборванный прогон) называется
        # один раз, а не строкой на каждую из защит.
        miss_all = np.all([np.isnan(scores[k]) for k in keys], axis=0) if keys else np.zeros(n, bool)
        if miss_all.any():
            dwarn.append(f"у {int(miss_all.sum())} из {n} эпизодов нет ни одного балла: "
                         "в расчетах всех защит они пропускаются")
        for k in keys:
            miss = int((np.isnan(scores[k]) & ~miss_all).sum())
            if miss:
                dwarn.append(f"{k}: нет балла у {miss} из {n} эпизодов (в расчетах этой защиты они пропускаются)")
        designs[(model, bench)] = Design(
            model=model, bench=bench, episode_ids=[e["episode_id"] for e in eps],
            role=role, group=group, suite=suite, hard=hard, task=task, task_split=task_split,
            inj=inj, tmpl=tmpl, cluster=cluster, texts=texts, scores=scores, keys=keys,
            suites=suites, buckets=buckets, bucket_of_pos=bucket_of_pos, checks=dict(ck),
            agent_last_in=agent_last, warnings=dwarn,
        )
    return designs, excl, warns
