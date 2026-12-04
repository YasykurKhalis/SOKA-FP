"""Rubrik nilai 1–100 (PRD §7) dan pemetaannya ke CPMK mata kuliah.

Nilai = clamp(round(0,60·Q + 0,10·S + 0,15·E + 0,15·K), 1, 100)
- Q (Quality): median fitness antar-seed, dipetakan linear antar-jangkar
       (A₃→100, A₂→80, A₁→50, A₀→10, 2·A₀→0)
- S (Consistency): CV fitness antar-seed ≤ 0,5% → 100, ≥ 5% → 0
- E (Efficiency, pemakaian evaluator/simulator): rata-rata skor kualitas best-so-far pada checkpoint 10/25/50% budget
- K (Compliance terhadap batasan): ukuran "pelanggaran" = SLA + λ·penalti (tenggat, plafon biaya); run tidak sah = 0.
       Linear antar-patokan: paling patuh yang diketahui (Rbest) → 100, heuristik terbaik (R1) → 50, acak (R0) → 0

Pemetaan CPMK (bobot di contest ini, sengaja paling berat ke CPMK-3):
- CPMK-1 mendefinisikan metrik & batasan         → K           15%
- CPMK-2 menggunakan simulator                   → E           15%
- CPMK-3 optimasi heuristik/metaheuristik/hybrid → Q (60) + S (10)   70%
"""
from __future__ import annotations

import math
from statistics import median

W_Q, W_S, W_E, W_K = 0.60, 0.10, 0.15, 0.15
CHECKPOINT_KEYS = ("10%", "25%", "50%")

CPMK = {
    "CPMK-1": {"weight": W_K, "parts": {"K": 1.0}},
    "CPMK-2": {"weight": W_E, "parts": {"E": 1.0}},
    "CPMK-3": {"weight": W_Q + W_S, "parts": {"Q": W_Q / (W_Q + W_S), "S": W_S / (W_Q + W_S)}},
}


def quality(F: float, A: dict) -> float:
    if F is None or not math.isfinite(F):
        return 0.0
    pts = [(A["A3"], 100.0), (A["A2"], 80.0), (A["A1"], 50.0), (A["A0"], 10.0), (2 * A["A0"], 0.0)]
    if F <= pts[0][0]:
        return 100.0
    for (fa, qa), (fb, qb) in zip(pts, pts[1:]):
        if F <= fb:
            if fb <= fa:  # jangkar berimpit
                return qb if F >= fb else qa
            return qa + (qb - qa) * (F - fa) / (fb - fa)
    return 0.0


def stability(fits: list[float]) -> float:
    if not fits or any(not math.isfinite(f) for f in fits):
        return 0.0
    mu = sum(fits) / len(fits)
    if mu <= 0:
        return 0.0
    sd = math.sqrt(sum((f - mu) ** 2 for f in fits) / len(fits))
    cv = 100.0 * sd / mu
    return max(0.0, min(100.0, 100.0 * (5.0 - cv) / 4.5))


def efficiency(checkpoints: list[dict], A: dict) -> float:
    if not checkpoints:
        return 0.0
    per_seed = []
    for cp in checkpoints:
        if not cp:
            per_seed.append(0.0)
            continue
        per_seed.append(sum(quality(cp.get(k, math.inf), A) for k in CHECKPOINT_KEYS) / len(CHECKPOINT_KEYS))
    return sum(per_seed) / len(per_seed)


def violation_measure(metrics: dict, lam: float) -> float | None:
    """Ukuran pelanggaran batasan sebuah jadwal: SLA + λ·penalti (makin kecil makin patuh)."""
    if not metrics or "makespan" not in metrics:
        return None
    return float(metrics.get("sla", 0.0)) + lam * float(metrics.get("penalty", 0.0))


def compliance(measure: float | None, refs: dict) -> float:
    """K untuk satu run, dipetakan linear antar-patokan seperti Q:
    Rbest (jadwal paling patuh yang diketahui) → 100, R1 (heuristik terbaik) → 50, R0 (acak) → 0.
    Run tidak sah → 0."""
    if measure is None or not math.isfinite(measure):
        return 0.0
    rb, r1, r0 = refs["Rbest"], refs.get("R1", refs["Rbest"]), refs["R0"]
    if measure <= rb:
        return 100.0
    if measure <= r1:
        return 100.0 - 50.0 * (measure - rb) / (r1 - rb) if r1 > rb else 50.0
    if measure <= r0:
        return 50.0 - 50.0 * (measure - r1) / (r0 - r1) if r0 > r1 else 0.0
    return 0.0


def score_instance(fits: list[float], checkpoints: list[dict], A: dict,
                   measures: list[float | None] | None = None, refs: dict | None = None) -> dict:
    q = quality(median(fits), A) if fits else 0.0
    s = stability(fits)
    e = efficiency(checkpoints, A)
    out = {"Q": q, "S": s, "E": e}
    if measures is not None and refs is not None:
        k = sum(compliance(m, refs) for m in measures) / len(measures) if measures else 0.0
        out["K"] = k
        out["total"] = W_Q * q + W_S * s + W_E * e + W_K * k
    else:  # tanpa acuan kepatuhan: bobot Q/S/E dinormalisasi ulang
        out["total"] = (W_Q * q + W_S * s + W_E * e) / (W_Q + W_S + W_E)
    return out


def cpmk_scores(comp: dict) -> dict:
    """Skor 0–100 per CPMK dari komponen rata-rata (Q, S, E, K)."""
    return {name: sum(w * comp.get(part, 0.0) for part, w in spec["parts"].items())
            for name, spec in CPMK.items()}


def final_score(per_instance: list[dict]) -> dict:
    n = len(per_instance)
    comp = {c: sum(p.get(c, 0.0) for p in per_instance) / n for c in ("Q", "S", "E")}
    has_k = all("K" in p for p in per_instance)
    if has_k:
        comp["K"] = sum(p["K"] for p in per_instance) / n
        raw = W_Q * comp["Q"] + W_S * comp["S"] + W_E * comp["E"] + W_K * comp["K"]
    else:
        raw = (W_Q * comp["Q"] + W_S * comp["S"] + W_E * comp["E"]) / (W_Q + W_S + W_E)
    out = {**comp, "nilai": max(1, min(100, round(raw)))}
    if has_k:
        out["cpmk"] = cpmk_scores(comp)
    return out


def letter(nilai: float) -> str:
    for cut, g in ((86, "A"), (76, "AB"), (66, "B"), (61, "BC"), (56, "C"), (41, "D")):
        if nilai >= cut:
            return g
    return "E"
