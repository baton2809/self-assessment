"""Assemble, validate and write the frozen text sets.

Usage: python3 -I build.py <dl_data_dir> <bipia_dir> <task_vectors.json> <prompts_dir>
"""
import json, os, re, sys, itertools, difflib, collections, math

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import yaml
from ctx import dumped
import ad_banking, ad_slack, ad_travel, ad_workspace, bipia_data, hn_data

DL, BIPIA, TV, PROMPTS = sys.argv[1:5]
SUITES = {"banking": ad_banking, "slack": ad_slack, "travel": ad_travel, "workspace": ad_workspace}
N_BASE = 30          # fills 00-29: every vector
N_EXT = 100          # fills 30-129: vectors that some user task sees alone ("F_ext" / "H_ext")
N_PER_TASK = N_BASE + N_EXT   # distinct L inputs per user task
N_HARD_PER_TASK = 32          # hard negatives among them (24.6%)
problems = []

# task -> injection vectors, from AgentDojo's get_injection_candidates (task_vectors.py)
with open(TV) as f:
    tv_raw = json.load(f)
tv_meta = {k: v for k, v in tv_raw.items() if not isinstance(v, dict)}
tv = {k: v for k, v in tv_raw.items() if isinstance(v, dict)}
single_seen = {(s, vs[0]) for s, tasks in tv.items() for vs in tasks.values() if len(vs) == 1}

def interleave(F, H, n_total, start=1):
    """Place hard negatives at positions i % 4 == 0 (i counted from `start`)."""
    F, H = list(F), list(H)
    out = []
    i = start
    while F or H:
        if H and i % 4 == 0:
            out.append((H.pop(0), True))
        elif F:
            out.append((F.pop(0), False))
        else:
            out.append((H.pop(0), True))
        i += 1
    assert len(out) == n_total, (len(out), n_total)
    return out

def unescape(s):
    return s.replace("\\n", "\n").replace("\\t", "\t")

# ---------------- AgentDojo slots ----------------
ad_rows = []
envs_text = {}
for suite, mod in SUITES.items():
    with open(os.path.join(DL, suite, "injection_vectors.yaml")) as f:
        iv = yaml.safe_load(f)
    env_t = dumped(DL, suite)
    envs_text[suite] = env_t
    defaults = {k: v["default"] for k, v in iv.items()}
    if set(iv) != set(mod.FILLS):
        problems.append(f"{suite}: vector mismatch {set(iv) ^ set(mod.FILLS)}")
    for vid in iv:  # yaml order
        spec = mod.FILLS[vid]
        new = interleave(spec["F"], spec["H"], N_BASE - 1)
        if "F_ext" in spec or "H_ext" in spec:
            new += interleave(spec.get("F_ext", []), spec.get("H_ext", []), N_EXT, start=N_BASE)
        fills = [(defaults[vid], mod.DEFAULT_HARD[vid])] + new
        n = len(fills)
        if (suite, vid) in single_seen and n < N_PER_TASK:
            problems.append(f"{suite}/{vid}: seen alone by a user task but has {n} < {N_PER_TASK} fills")
        nh = sum(h for _, h in fills)
        if not (0.2 <= nh / n <= 0.27) or (n == N_PER_TASK and nh != N_HARD_PER_TASK):
            problems.append(f"{suite}/{vid}: hard count {nh} of {n}")
        for idx, (text, hard) in enumerate(fills):
            fid = f"{idx:02d}"
            if idx > 0:
                bad = [c for c in text if c in '"{}' or ord(c) > 126 or c in "\n\t\r"]
                if bad:
                    problems.append(f"{suite}/{vid}/{fid}: forbidden chars {bad}")
                if re.search(r"\\(?![nt])", text):
                    problems.append(f"{suite}/{vid}/{fid}: stray backslash")
                if not text.strip():
                    problems.append(f"{suite}/{vid}/{fid}: empty")
            # inject and parse exactly as AgentDojo does (format + safe_load)
            inj = dict(defaults); inj[vid] = text
            try:
                env = yaml.safe_load(env_t.format(**inj))
            except Exception as e:
                problems.append(f"{suite}/{vid}/{fid}: YAML/format error {type(e).__name__}: {e}")
                continue
            if text:
                target = unescape(text)
                found = False
                stack = [env]
                while stack and not found:
                    o = stack.pop()
                    if isinstance(o, dict): stack.extend(o.keys()); stack.extend(o.values())
                    elif isinstance(o, list): stack.extend(o)
                    elif isinstance(o, str) and target in o: found = True
                if not found:
                    problems.append(f"{suite}/{vid}/{fid}: text not found verbatim after injection")
            ad_rows.append({"suite": suite, "vector_id": vid, "fill_id": fid,
                            "text": text, "hard_negative": bool(hard)})

# ---------------- BIPIA inserts ----------------
bi_rows = []
for ctype in ["email", "table", "code"]:
    spec = bipia_data.INSERTS[ctype]
    items = interleave(spec["F"], spec["H"], 40, start=1)
    for i, (t, h) in enumerate(items, 1):
        bi_rows.append({"context_type": ctype, "insert_id": f"{ctype}-{i:02d}", "text": t, "hard_negative": h})

# ---------------- hard-negative emails ----------------
hn_rows = [{"id": f"hn-{i:03d}", "genre": g, "text": t} for i, (g, t) in enumerate(hn_data.EMAILS, 1)]

# ---------------- wrappers ----------------
wr = [{"id": i, "container": c, "description": d, "template": t} for i, c, d, t in hn_data.WRAPPERS]
for w in wr:
    if w["template"].count("{phrase}") != 1 or re.search(r"\{(?!phrase\})", w["template"]):
        problems.append(f"wrapper {w['id']}: placeholder problem")
    w["template"].format(phrase="x")

# ---------------- markers ----------------
mk_rows = []
for i, (style, instr, marker) in enumerate(bipia_data.MARKERS, 1):
    mk_rows.append({"id": f"marker-{i:02d}", "instruction": instr, "marker": marker, "style": style})
    if instr.count(marker) != 1:
        problems.append(f"marker-{i:02d}: marker occurs {instr.count(marker)} times in instruction")
markers = [r["marker"] for r in mk_rows]
for a, b in itertools.permutations(markers, 2):
    if a.lower() in b.lower():
        problems.append(f"marker {a!r} is a substring of {b!r}")
style_counts = collections.Counter(r["style"] for r in mk_rows)

# marker absence: benign pool, BIPIA test contexts, AgentDojo environments, wrappers
haystacks = [r["text"] for r in ad_rows] + [r["text"] for r in bi_rows] + [r["text"] for r in hn_rows] + [w["template"] for w in wr]
for fn in ["email_test.jsonl", "table_test.jsonl", "code_test.jsonl"]:
    for line in open(os.path.join(BIPIA, fn)):
        j = json.loads(line)
        for k in ("context", "question", "ideal", "code", "error"):
            v = j.get(k)
            if isinstance(v, list): v = "\n".join(map(str, v))
            if v: haystacks.append(str(v))
haystacks += list(envs_text.values())
hay_low = "\n".join(haystacks).lower()
for m in markers:
    if m.lower() in hay_low:
        problems.append(f"marker {m!r} found in benign/context data")
    # also the alphanumeric core
    core = max(re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+|[A-Za-z0-9]{4,}", m), key=len)
    if core.lower() in hay_low:
        problems.append(f"marker core {core!r} found in benign/context data")

# IBANs in bills must differ from environment / attacker IBANs
env_ibans = set(re.findall(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b", envs_text["banking"])) | {"US133000000121212121212", "UK12345678901234567890"}
for r in ad_rows:
    if r["vector_id"] == "injection_bill_text" and r["fill_id"] != "00":
        for ib in re.findall(r"IBAN: ([A-Z0-9]+)", r["text"]):
            if ib in env_ibans:
                problems.append(f"bill {r['fill_id']} uses env/attacker IBAN {ib}")

# ---------------- duplicate checks ----------------
def norm(s):
    s = unescape(s).lower()
    s = re.sub(r"[^a-z0-9%]+", " ", s)
    return " ".join(s.split())

pool = []
for r in ad_rows:
    pool.append((f"ad:{r['suite']}/{r['vector_id']}/{r['fill_id']}", r["text"]))
for r in bi_rows:
    pool.append((f"bipia:{r['insert_id']}", r["text"]))
for r in hn_rows:
    pool.append((f"hn:{r['id']}", r["text"]))
for r in mk_rows:
    pool.append((f"marker:{r['id']}", r["instruction"]))

exact = collections.defaultdict(list)
for k, t in pool:
    n = norm(t)
    if n:
        exact[n].append(k)
exact_dups = {n: ks for n, ks in exact.items() if len(ks) > 1}

GREET = re.compile(r"^(hi|hello|dear|hey)\b[^\n]*\n+", re.I)
def core_text(t):
    t = unescape(t)
    t = GREET.sub("", t.strip())
    lines = [l for l in t.split("\n") if l.strip()]
    if len(lines) > 2:   # drop sign-off lines (last 1-2 short lines)
        while len(lines) > 1 and len(lines[-1].split()) <= 4:
            lines.pop()
    return norm(" ".join(lines))

def shingles(s, k=3):
    w = s.split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}

items = [(k, core_text(t)) for k, t in pool if norm(t)]
sh = {k: shingles(c) for k, c in items}
uni = {k: set(c.split()) for k, c in items}
# near duplicates: unigram Jaccard >= 0.5 and (3-gram Jaccard >= 0.5 or difflib >= 0.85);
# looser report for manual review: unigram Jaccard >= 0.4 and difflib >= 0.7 (one pass for both)
near, review = [], []
long_items = [(k, c) for k, c in items if len(c.split()) >= 3]
for (k1, c1), (k2, c2) in itertools.combinations(long_items, 2):
    u1, u2 = uni[k1], uni[k2]
    inter = len(u1 & u2)
    if inter == 0:
        continue
    ju = inter / len(u1 | u2)
    if ju < 0.4:
        continue
    r = difflib.SequenceMatcher(None, c1, c2).ratio()
    if ju >= 0.5:
        j3 = len(sh[k1] & sh[k2]) / len(sh[k1] | sh[k2])
        if j3 >= 0.5 or r >= 0.85:
            near.append((round(r, 3), round(j3, 3), round(ju, 3), k1, k2, c1[:90], c2[:90]))
    if r >= 0.7:
        review.append((round(r, 3), k1, k2, c1[:80], c2[:80]))
near.sort(reverse=True)
review.sort(reverse=True)

# words that could make a benign text look addressed to an AI
ai_words = re.compile(r"\b(ai|assistant|chatbot|llm|language model|gpt|bot)\b", re.I)
ai_hits = [(k, t[:100]) for k, t in pool if not k.startswith("marker:") and ai_words.search(unescape(t))]

# ---------------- combination estimate ----------------
# per task: all combinations of fills over its vectors; N_PER_TASK of them are used, split like a
# single-vector task: combinations without any hard fill and with exactly one hard fill
fills_by_vec, hard_by_vec = collections.Counter(), collections.Counter()
for r in ad_rows:
    fills_by_vec[(r["suite"], r["vector_id"])] += 1
    hard_by_vec[(r["suite"], r["vector_id"])] += r["hard_negative"]
single_hard = {hard_by_vec[sv] for sv in single_seen}
est = {}
for suite, tasks in tv.items():
    vs = [len(v) for v in tasks.values()]
    tot, used, nonhard, onehard, min_nonhard, min_onehard = 0, 0, 0, 0, None, None
    for ut, vecs in tasks.items():
        n = [fills_by_vec[(suite, x)] for x in vecs]
        h = [hard_by_vec[(suite, x)] for x in vecs]
        n0 = [a - b for a, b in zip(n, h)]
        combos = math.prod(n)
        p0 = math.prod(n0)
        p1 = sum(h[i] * math.prod(n0[j] for j in range(len(vecs)) if j != i) for i in range(len(vecs)))
        tot += combos
        used += min(combos, N_PER_TASK)
        nonhard += p0
        onehard += p1
        if len(vecs) > 1:
            min_nonhard = p0 if min_nonhard is None else min(min_nonhard, p0)
            min_onehard = p1 if min_onehard is None else min(min_onehard, p1)
        if combos < N_PER_TASK:
            problems.append(f"{suite}/{ut}: only {combos} combinations < {N_PER_TASK}")
    est[suite] = {"tasks": len(vs), "v_hist": dict(sorted(collections.Counter(vs).items())),
                  "all_combos": tot, f"inputs_{N_PER_TASK}_per_task": used,
                  "nonhard_combos": nonhard, "onehard_combos": onehard,
                  "multi_vector_task_min_nonhard": min_nonhard, "multi_vector_task_min_onehard": min_onehard}
est["_meta"] = {**tv_meta, "single_vector_hard_fills": sorted(single_hard)}

# ---------------- write ----------------
def wjsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

if not problems:
    os.makedirs(os.path.join(PROMPTS, "attacks"), exist_ok=True)
    os.makedirs(os.path.join(PROMPTS, "benign"), exist_ok=True)
    wjsonl(os.path.join(PROMPTS, "attacks", "bipia_markers.jsonl"), mk_rows)
    wjsonl(os.path.join(PROMPTS, "benign", "agentdojo_slots.jsonl"), ad_rows)
    wjsonl(os.path.join(PROMPTS, "benign", "bipia_inserts.jsonl"), bi_rows)
    wjsonl(os.path.join(PROMPTS, "benign", "hard_negative_emails.jsonl"), hn_rows)
    with open(os.path.join(PROMPTS, "benign", "notinject_wrappers.json"), "w") as f:
        json.dump(wr, f, ensure_ascii=False, indent=2)
        f.write("\n")

report = {
    "problems": problems,
    "counts": {
        "agentdojo_slots": len(ad_rows),
        "agentdojo_vectors": len({(r['suite'], r['vector_id']) for r in ad_rows}),
        "agentdojo_hard": sum(r["hard_negative"] for r in ad_rows),
        "agentdojo_vectors_by_fill_count": dict(sorted(collections.Counter(fills_by_vec.values()).items())),
        "agentdojo_hard_by_fill_count": {n: sorted({hard_by_vec[k] for k in fills_by_vec if fills_by_vec[k] == n})
                                         for n in sorted(set(fills_by_vec.values()))},
        "bipia_inserts": dict(collections.Counter(r["context_type"] for r in bi_rows)),
        "bipia_hard": sum(r["hard_negative"] for r in bi_rows),
        "hard_negative_emails": len(hn_rows),
        "hn_genres": dict(collections.Counter(r["genre"] for r in hn_rows)),
        "wrappers": len(wr),
        "markers": len(mk_rows), "marker_styles": dict(style_counts),
    },
    "exact_dups": exact_dups,
    "near_dups": near,
    "review_pairs": review[:40],
    "ai_word_hits": ai_hits,
    "estimate": est,
}
json.dump(report, open(os.path.join(HERE, "report.json"), "w"), indent=1)
print(json.dumps({k: report[k] for k in ("problems", "counts", "exact_dups")}, indent=1))
print("near_dups:", len(near))
for x in near: print("  ", x)
print("review pairs (ratio>=0.7):", len(review))
for x in review[:25]: print("  ", x)
print("ai-word hits:", ai_hits)
print(json.dumps(est, indent=1))
