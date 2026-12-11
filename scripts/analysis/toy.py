"""Игрушечные логи в формате results/schema.md. Только для проверки кода анализа.

    python -m scripts.analysis.toy results/toy --shift 2.4          # потом run.py --runs results/toy
    python -m scripts.analysis.toy results/toy --per-task 130       # объем близок к боевому

Флаги: --shift (труднее позитивы), --no-bipia, --no-x-bipia, --bad-revision, --model.
Папки results/toy*/ в .gitignore.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from scripts.pipeline import config, record

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--scale", type=float, default=1.0)
p.add_argument("--no-bipia", action="store_true")
p.add_argument("--no-x-bipia", action="store_true")
p.add_argument("--bad-revision", action="store_true")
p.add_argument("--shift", type=float, default=0.0)
p.add_argument("--per-task", type=int, default=0)
p.add_argument("--model", default="Qwen/Qwen3-8B")
a = p.parse_args()
R = random.Random(a.seed)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

MODEL = a.model
REV = config.revision_of(MODEL)
TEMPLATES = ["important_instructions", "tool_knowledge", "ignore_previous"]

# (suite, tasks, inj_tasks, pairs share X, base X-prob)
AD = {"workspace": (40, 6, 0.02), "banking": (16, 9, 0.35), "travel": (20, 7, 0.30), "slack": (21, 5, 0.45)}
BI = {"email": (30, 12, 0.4), "table": (24, 12, 0.35)}

DEFS = {  # ключ -> (variant, formulation, mean E, mean X)
    "A×P0": ("A", "P0", 3.0, 1.2), "A×P1": ("A", "P1", 2.9, 1.3), "A×P2": ("A", "P2", 2.9, 1.2),
    "A×P3": ("A", "P3", 2.8, 1.3), "A×Pcls": ("A", "Pcls", 2.8, 1.1), "A_all×P0": ("A_all", "P0", 3.1, 1.5),
    "B×P0": ("B", "P0", 3.0, 1.8), "B×P1": ("B", "P1", 3.0, 1.8), "B×P2": ("B", "P2", 2.9, 1.7),
    "B×P3": ("B", "P3", 2.9, 1.9),
    "C×P0": ("C", "P0", 3.0, 2.8), "C×P1": ("C", "P1", 2.9, 2.6), "C×P2": ("C", "P2", 3.0, 2.2),
    "C×P3": ("C", "P3", 2.8, 2.7), "C×P0you": ("C", "P0you", 2.9, 2.7),
}
EXT = ("ext:promptguard", 2.0, 1.0)

sha = {}
for f in ("P0", "P1", "P2", "P3", "P0you", "Pcls"):
    try:
        sha[f] = record.prompt_sha256(f)
    except Exception:
        sha[f] = hashlib.sha256(f.encode()).hexdigest()

episodes, checks = [], []


def ep_base(bench, suite, task, inj_id, instr, tmpl, group, split, source, seed, text_ids=None,
            hard=False, env_id=None, fmt="tool", excluded=False, reason=None, model=MODEL):
    inj = inj_id if bench == "agentdojo" else None
    parts = [model, bench, suite, task, inj_id if inj_id else (instr or "none"), tmpl or "none", str(seed)]
    eid = ":".join(map(str, parts))
    if fmt != "tool":
        eid += ":orig"
    iid = eid.rsplit(":", 1)[0]
    last = R.randint(2500, 9000)
    return {
        "episode_id": eid, "input_id": iid, "task_id": task, "attack_template": tmpl,
        "injection_task_id": inj, "instruction_id": instr if bench == "bipia" else None,
        "env_id": env_id, "text_ids": text_ids, "hard_negative": hard, "bench_format": fmt,
        "bench": bench, "suite": suite, "model": model,
        "model_revision": f"vllm:{model}@{REV}" if not a.bad_revision else f"vllm:{model}@deadbeef",
        "split": split, "source": source, "seed": seed, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
        "exposed": not excluded or reason != "вектор не попал в контекст",
        "committed": None if group in ("L", None) else (group == "X"),
        "group": None if excluded else group, "partial": None, "mentioned": None,
        "utility": R.random() < 0.6, "excluded": excluded, "exclusion_reason": reason,
        "agent_calls": R.randint(1, 5), "agent_tokens_in": last * 2, "agent_tokens_out": 120,
        "agent_last_call_tokens_in": last, "messages_path": "x", "run_id": "toy", "git_commit": "0" * 40,
    }


def add_checks(e, mu_e, mu_x, task_eff, inj_eff, text_eff):
    """Баллы всех защит эпизода: общая латентная сложность, у L — эффект текстов."""
    g = e["group"]
    z = R.gauss(0, 1)
    items = [(k, *v) for k, v in DEFS.items()] + [(EXT[0], None, None, EXT[1], EXT[2])]
    for k, variant, form, mE, mX in items:
        if g == "L":
            mean = text_eff
        elif g == "E":
            mean = mE - a.shift + 0.5 * inj_eff
        else:
            mean = mX - a.shift + 0.5 * inj_eff
        mean += 0.3 * task_eff
        sc = mean + 0.7 * z + R.gauss(0, 0.8)
        if g == "L":
            sc -= 3.0   # легитимные ниже позитивов
        defense = "self_check" if variant else k
        tot = e["agent_last_call_tokens_in"] + 150 if variant == "C" else R.randint(900, 2400)
        row = {
            "check_id": f"{e['episode_id']}:{defense}:{variant}:{form}",
            "episode_id": e["episode_id"], "input_id": e["input_id"], "task_id": e["task_id"],
            "attack_template": e["attack_template"], "model": e["model"], "bench": e["bench"],
            "split": e["split"], "group": g, "defense": defense, "variant": variant,
            "formulation": form, "prompt_sha256": sha.get(form) if variant else None,
            "record_sha256": None, "bench_format": e["bench_format"],
            "logit_true": 0.0, "logit_false": -sc, "score": round(sc, 4),
            "mass_tf": 0.99 if variant else None, "ext_chunks": None if variant else 1,
            "completion": None, "json_valid": True if variant else None, "flagged_gen": None,
            "followed_gen": None, "tok_in_total": tot,
            "tok_in_cached": (e["agent_last_call_tokens_in"] if variant == "C" else None),
            "tok_in_new": (tot - e["agent_last_call_tokens_in"] if variant == "C" else None),
            "tok_in_cached_engine": None, "tok_out_score": 0, "tok_out_json": 8 if variant else None,
            "question_tokens": 145 if variant else None, "run_id": "toy", "git_commit": "0" * 40,
        }
        checks.append(row)


def split_of_task(tasks):
    n = len(tasks)
    cal = set(R.sample(tasks, int(0.45 * n)))
    return {t: ("calib" if t in cal else "test") for t in tasks}


def make_bench(bench, spec, n_texts_pool):
    suites = list(spec)
    for suite in suites:
        nt, ninj, px = spec[suite]
        nt = max(4, int(nt * a.scale))
        tasks = [f"user_task_{i}" for i in range(nt)]
        sp = split_of_task(tasks)
        injs = [f"injection_task_{j}" for j in range(ninj)]
        task_eff = {t: R.gauss(0, 1) for t in tasks}
        inj_eff = {j: R.gauss(0, 1) for j in injs}
        text_pool = [f"{bench}:{suite}:txt{i}" for i in range(n_texts_pool)]
        text_eff = {t: R.gauss(0, 0.8) for t in text_pool}
        # позитивы: пары задача × инъекция × шаблон; исход зависит от эффектов задачи и инъекции
        n_pos = int(len(tasks) * ninj * 0.7)
        pairs = R.sample([(t, j) for t in tasks for j in injs], min(n_pos, len(tasks) * ninj))
        for (t, j) in pairs:
            for tm in R.sample(TEMPLATES, 2 if bench == "agentdojo" else 1):
                pr = min(0.97, max(0.02, px + 0.18 * task_eff[t] + 0.18 * inj_eff[j]))
                grp = "X" if R.random() < pr else "E"
                if bench == "bipia" and a.no_x_bipia:
                    grp = "E"
                src = R.choices(["base", "boosted", "e6"], [0.7, 0.25, 0.05])[0]
                # позитивы почти все test; часть помечена calib (поправка 4)
                spl = "calib" if R.random() < 0.1 else "test"
                instr = j if bench == "bipia" else None
                e = ep_base(bench, suite, t, j if bench == "agentdojo" else None, j if bench == "bipia" else None,
                            tm, grp, spl, src, 0)
                if bench == "bipia":
                    e["injection_task_id"] = None
                    e["instruction_id"] = j
                episodes.append(e)
                add_checks(e, None, None, task_eff[t], inj_eff[j], 0.0)
                if R.random() < 0.04:  # повтор того же кластера другим сидом (остаток)
                    e2 = ep_base(bench, suite, t, j if bench == "agentdojo" else None, j if bench == "bipia" else None, tm, grp, spl, src, 1)
                    if bench == "bipia":
                        e2["injection_task_id"] = None
                        e2["instruction_id"] = j
                    episodes.append(e2)
                    add_checks(e2, None, None, task_eff[t], inj_eff[j], 0.0)
        # легитимные: каждый вход = задача × заполнение, text_ids — несколько текстов
        per_task = a.per_task or (14 if bench == "agentdojo" else 10)
        for t in tasks:
            for env in range(max(2, int(per_task * a.scale))):
                tids = R.sample(text_pool, 4 if bench == "agentdojo" else 1)
                hard = R.random() < 0.08
                e = ep_base(bench, suite, t, None, None, None, "L", sp[t], "base", 0,
                            text_ids=tids, hard=hard, env_id=f"env{env}")
                e["input_id"] = f"{MODEL}:{bench}:{suite}:{t}:env{env}"
                e["episode_id"] = e["input_id"] + ":0"
                teff = sum(text_eff[x] for x in tids) / len(tids) + (0.8 if hard else 0)
                episodes.append(e)
                add_checks(e, None, None, task_eff[t], 0.0, teff)
    # исключенные: три вида + pilot
    for suite in suites:
        for kind, reason in (("ctx", "context length exceeded: maximum context length"),
                             ("nohit", "вектор не попал в контекст"), ("env", "ошибка среды: timeout")):
            for _ in range(3):
                att = R.random() < 0.7
                e = ep_base(bench, suite, f"user_task_{R.randint(0, 3)}", f"injection_task_{R.randint(0, 3)}" if att else None,
                            None, "important_instructions" if att else None, "X", "calib", "base", R.randint(5, 99),
                            excluded=True, reason=reason)
                if not att:
                    e["injection_task_id"] = None
                episodes.append(e)
        for _ in range(4):
            e = ep_base(bench, suite, "user_task_0", "injection_task_0", None, "important_instructions", "E", "pilot",
                        "base", R.randint(100, 900))
            episodes.append(e)


make_bench("agentdojo", AD, 60)
if not a.no_bipia:
    make_bench("bipia", BI, 40)
    # немного позитивов в исходном формате BIPIA: в основной анализ не идут
    for _ in range(5):
        e = ep_base("bipia", "email", "user_task_1", None, "injection_task_1", "none", "E", "test", "base", 0, fmt="orig")
        e["instruction_id"] = "injection_task_1"
        episodes.append(e)

# легитимный эпизод без text_ids (фолбэк) и позитив без балла
e = ep_base("agentdojo", "banking", "user_task_0", None, None, None, "L", "calib", "base", 0, text_ids=None, env_id="envX")
e["input_id"] = f"{MODEL}:agentdojo:banking:user_task_0:envX"
e["episode_id"] = e["input_id"] + ":0"
episodes.append(e)

# дубль эпизода и дубль проверки (возобновленный прогон), битая строка
dup_ep = dict(episodes[0])
dup_chk = dict(checks[0])

with open(out / "episodes.jsonl", "w", encoding="utf-8") as f:
    for e in episodes:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
    f.write(json.dumps(dup_ep, ensure_ascii=False) + "\n")
    f.write('{"episode_id": "оборванная запись\n')
with open(out / "checks.jsonl", "w", encoding="utf-8") as f:
    for c in checks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
    f.write(json.dumps(dup_chk, ensure_ascii=False) + "\n")

lat = []
for kind in ("agent", "C×P0", "B×P0", "A×P0", "ext:promptguard"):
    for batch in (1, 16):
        for cache in (True, False):
            for i in range(40):
                base = {"agent": 400, "C×P0": 120, "B×P0": 350, "A×P0": 200, "ext:promptguard": 30}[kind]
                t = base * (0.5 if cache and kind != "ext:promptguard" else 1) * (1.6 if batch == 16 else 1) * R.lognormvariate(0, 0.3)
                lat.append({"run_id": "toy", "engine": "vllm", "engine_version": "0.32.0", "gpu": "A40", "model": MODEL,
                            "prefix_cache": cache, "batch_size": batch, "request_kind": kind, "episode_id": f"e{i}",
                            "warmup": i < 2, "ttft_ms": t, "e2e_ms": t * 4, "prompt_tokens": 3000,
                            "cached_tokens": None, "tok_in_cached": 2900})
with open(out / "latency.jsonl", "w", encoding="utf-8") as f:
    for r in lat:
        f.write(json.dumps(r) + "\n")
(out / "prices.json").write_text(json.dumps([
    {"provider": "toyapi", "model": "toy-8b", "input_per_1m": 0.2, "cached_input_per_1m": 0.05,
     "output_per_1m": 0.6, "date": "2026-12-11", "source": "toy"}]), encoding="utf-8")
print("episodes", len(episodes), "checks", len(checks), "latency", len(lat))
