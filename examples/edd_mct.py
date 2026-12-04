"""Contoh 1 — heuristik EDD-MCT (0 FE): task diurutkan deadline, dikirim ke VM dengan completion time
terkecil berdasarkan ESTIMASI. Urutan eksekusi di tiap VM = deadline (EDD)."""
from soka_sdk import run


def solve(problem, evaluate, rng):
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
    prio = list(problem.deadline) if problem.deadline else None
    return assign, prio


if __name__ == "__main__":
    run(solve)
