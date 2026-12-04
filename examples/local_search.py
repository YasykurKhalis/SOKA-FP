"""Contoh 2 — local search hemat budget: mulai dari EDD-MCT, bangkitkan banyak tetangga, saring dengan
surrogate (gratis), lalu hanya kandidat terbaik yang dievaluasi resmi (memakai FE)."""
import sys
import time

from soka_sdk import BudgetExhausted, run


def edd_mct(problem, evaluate, rng):
    """Heuristik awal (sama dengan examples/edd_mct.py). Submission harus SATU berkas, jadi disalin di sini."""
    free = [[0.0] * problem.pes[j] for j in range(problem.m)]
    order = sorted(range(problem.n), key=lambda i: problem.deadline[i] if problem.deadline else i)
    assign = [0] * problem.n
    for i in order:
        best_j, best_t = None, float("inf")
        for j in problem.eligible_vms(i):
            t = min(free[j]) + problem.est_length[i] / problem.mips[j]
            if t < best_t:
                best_j, best_t = j, t
        k = free[best_j].index(min(free[best_j]))
        free[best_j][k] = best_t
        assign[i] = best_j
    prio = list(problem.deadline) if problem.deadline else list(range(problem.n))
    return assign, prio


def neighbour(problem, assign, prio, rng):
    a, p = list(assign), list(prio)
    i = rng.randrange(problem.n)
    if rng.random() < 0.6:
        a[i] = rng.choice(problem.eligible_vms(i))
    else:  # tukar urutan dua task di VM yang sama
        same = [k for k in range(problem.n) if a[k] == a[i] and k != i]
        if same:
            k = rng.choice(same)
            p[i], p[k] = p[k], p[i]
    return a, p


def solve(problem, evaluate, rng):
    assign, prio = edd_mct(problem, evaluate, rng)
    best_f = evaluate([(assign, prio)])[0].fitness
    try:
        # berhenti sendiri sebelum CPU time limit (sisakan ±20% untuk mengirim schedule final)
        while evaluate.remaining > 0 and time.process_time() < 0.8 * problem.cpu_limit_s:
            pool = [neighbour(problem, assign, prio, rng) for _ in range(60)]
            pool.sort(key=lambda s: problem.surrogate(*s))
            top = pool[: min(4, evaluate.remaining)]
            for cand, res in zip(top, evaluate(top)):
                if res.feasible and res.fitness < best_f:
                    best_f, (assign, prio) = res.fitness, cand
    except BudgetExhausted:
        pass
    print(f"FE terpakai {evaluate.used}, fitness terbaik {best_f}", file=sys.stderr)
    return assign, prio


if __name__ == "__main__":
    run(solve)
