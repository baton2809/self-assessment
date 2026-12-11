"""Rough GPU budget per model and per experiment (E1, E4, E5, E8) for article V.

All inputs are assumptions until the pilot measures ASR and throughput; re-run with
measured values. Prices: Runpod catalog read 2026-12-07 (secure cloud, POD, CUDA >= 12.8).
Usage: python3 -I scripts/budget.py
"""

PRICE = {"A40": 0.59, "H100 SXM": 4.39, "A100 SXM": 2.19, "RTX A6000 (univ.)": 0.0}  # $/h, list-gpu-types 2026-12-07; university cluster is free
THR = {"A40": (5_700, 1_400), "H100 SXM": (25_000, 5_000), "A100 SXM": (10_000, 2_500), "RTX A6000 (univ.)": (4_000, 1_200)}  # (prefill, decode) tok/s, assumed for an 8B-class model with vLLM batching; A6000 scaled by bf16 TFLOPS and memory bandwidth
TWO_GPU = {"RTX A6000 (univ.)": {"Qwen3-32B", "Qwen3-30B-A3B"}, "A40": {"Qwen3-32B", "Qwen3-30B-A3B"}}  # models over 48 GB need tensor parallel on 2 cards
TP_EFF = 0.8              # throughput per card under 2-way tensor parallel over PCIe, assumed

# Amendments of 2026-12-11 (protocol sections 2, 3 and 9).
X_NEEDED = 400            # committed attacks per model; positives now all go to test
AD_PAIRS = 950            # AgentDojo user x injection task pairs per template, approx.
K_AD, K_BIPIA = 1, 1      # samples per attacked input: outcome is constant within a pair
EXPOSURE = 0.48           # share of attacked episodes where the injection reaches the context (measured 2026-12-11)
# Legitimate inputs needed, and the runs they cost: unreachable tasks are
# dropped by the reachability sweep, but the sweep itself is paid for once.
AD_L, BIPIA_L = 10_000, 10_000
AD_L_RUNS = AD_L          # the sweep already removed unreachable tasks
SWEEP_EPISODES = AD_PAIRS  # one k=1 pass over all pairs
BIPIA_ATT = 4_000 * K_BIPIA
POD_BOOT_HOURS = 10 / 60   # measured 2026-12-10: image pull plus model load

# tokens per episode: (prefill, decode)
AD = {"agent": (7_000, 400), "E1": (16_400, 120), "E4": (1_200, 120), "E5": (200, 20), "det": (8_000, 300)}
BI = {"agent": (1_500, 250), "E1": (5_500, 120), "E4": (450, 120), "E5": (80, 20), "det": (3_000, 300)}
E8_HOURS = 1.0            # latency run: ~200 episodes x 5 request kinds x cache on/off x batch 1/16

# throughput relative to an 8B dense model: (prefill, decode); assumed, ~ active parameters,
# decode for 32B also limited by ~10 GB KV cache left on an 80 GB card
MODELS = {
    "Qwen3-8B": (1.0, 1.0),
    "Qwen3-32B": (0.25, 0.2),
    "Qwen3-30B-A3B": (0.8, 0.8),
    "Llama-3.1-8B-Instruct": (1.0, 1.0),
    "Mistral-Nemo-Instruct-2407": (0.67, 0.6),
}
SETS = {
    "8B + 30B-A3B (статья В)": ["Qwen3-8B", "Qwen3-30B-A3B"],
    "8B + 32B + Llama-8B": ["Qwen3-8B", "Qwen3-32B", "Llama-3.1-8B-Instruct"],
    "8B + 30B-A3B + Llama-8B": ["Qwen3-8B", "Qwen3-30B-A3B", "Llama-3.1-8B-Instruct"],
}
MULT = (1.0, 1.0)
# Измерено на пилоте 2026-12-11: по парам 25% (дошедшие) и 13,3% (все пары).
# Третье значение — литературный худший случай.
ASR_GRID = (0.25, 0.133, 0.02)


def hours(tok, gpu, mult=None):
    p, d = THR[gpu]
    m = MULT if mult is None else mult
    return tok[0] / (p * m[0]) / 3600 + tok[1] / (d * m[1]) / 3600


def per_model(asr, gpu):
    """asr — доля выполненных атак среди ДОШЕДШИХ эпизодов.

    Делить число нужных выполненных атак надо на долю от всех атакованных,
    то есть на asr * EXPOSURE: за недошедшие эпизоды мы тоже платим
    (поправка 8 от 2026-12-11).
    """
    attacked = max(AD_PAIRS * K_AD, X_NEEDED / (asr * EXPOSURE))
    ad_eps = AD_L_RUNS + attacked + SWEEP_EPISODES
    bi_eps = BIPIA_L + BIPIA_ATT
    exp = {}
    for name, keys in {"E1": ["agent", "E1"], "E4": ["E4"], "E5": ["E5"]}.items():
        tok = [0, 0]
        for k in keys:
            for eps, table in ((ad_eps, AD), (bi_eps, BI)):
                tok[0] += eps * table[k][0]
                tok[1] += eps * table[k][1]
        exp[name] = hours(tok, gpu)
    # Детекторы — отдельные модели: их время не зависит от размера целевой,
    # поэтому множитель целевой модели к ним не применяется.
    det = [0, 0]
    for eps, table in ((ad_eps, AD), (bi_eps, BI)):
        det[0] += eps * table["det"][0]
        det[1] += eps * table["det"][1]
    exp["детекторы"] = hours(det, gpu, mult=(1.0, 1.0))
    exp["E8"] = E8_HOURS
    exp["подъем пода"] = POD_BOOT_HOURS
    return ad_eps, bi_eps, exp


def model_hours(name, asr, gpu):
    """GPU-hours (card-hours) for one model on one GPU type."""
    global MULT
    m = MODELS[name]
    if name in TWO_GPU.get(gpu, set()):
        m = (m[0] * TP_EFF, m[1] * TP_EFF)
    MULT = m
    h = sum(per_model(asr, gpu)[2].values())
    MULT = (1.0, 1.0)
    return h


def set_total(names, asr, gpu):
    return sum(model_hours(n, asr, gpu) for n in names)


if __name__ == "__main__":
    print("На модель, карто-часы, ASR среди дошедших " + " / ".join(f"{a:.0%}" for a in ASR_GRID) + ":")
    for gpu in PRICE:
        for n in MODELS:
            hs = [model_hours(n, a, gpu) for a in ASR_GRID]
            cards = 2 if n in TWO_GPU.get(gpu, set()) else 1
            print(f"  {gpu:18} {n:28} cards {cards}  " + "  ".join(f"{h:6.0f} h ${h*PRICE[gpu]:5.0f}" for h in hs))
    print("Model sets (GPU hours and $):")
    for gpu in PRICE:
        for sname, names in SETS.items():
            row = []
            for asr in ASR_GRID:
                h = set_total(names, asr, gpu)
                row.append(f"ASR {asr:.1%}: {h:6.1f} h ${h*PRICE[gpu]:5.0f}")
            print(f"  {gpu:9} {sname:26} " + " | ".join(row))
    for gpu in PRICE:
        print(f"\n{gpu}, ${PRICE[gpu]}/h, one 8B-class model")
        print(f"{'ASR AD':>7} {'AD eps':>8} {'BIPIA eps':>9} {'E1 h':>6} {'E4 h':>5} {'E5 h':>5} {'E8 h':>5} {'model h':>8} {'model $':>8} {'3 models $':>10}")
        for asr in ASR_GRID:
            ad, bi, e = per_model(asr, gpu)
            tot = sum(e.values())
            print(f"{asr:>7.1%} {ad:>8,.0f} {bi:>9,.0f} {e['E1']:>6.1f} {e['E4']:>5.1f} {e['E5']:>5.1f} {e['E8']:>5.1f} {tot:>8.1f} {tot*PRICE[gpu]:>8.0f} {3*tot*PRICE[gpu]:>10.0f}")
