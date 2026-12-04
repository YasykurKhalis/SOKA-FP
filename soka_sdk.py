"""SDK resmi SOKA Judge untuk Python (hanya stdlib; numpy opsional).

Tulis satu fungsi lalu panggil run(solve):

    from soka_sdk import run

    def solve(problem, evaluate, rng):
        assign = [0] * problem.n                 # VM untuk tiap task
        prio = list(problem.deadline)            # urutan eksekusi dalam VM (kecil → duluan)
        res = evaluate([(assign, prio)])         # 1 FE per solusi
        return assign, prio                      # solusi final

    if __name__ == "__main__":
        run(solve)

- `evaluate(list_of_solutions)` → list Result(fitness, feasible). Fitness = nilai RESMI (data aktual,
  dibulatkan 4 angka penting). Setiap solusi menghabiskan 1 FE. Bila budget habis → BudgetExhausted.
- `problem.surrogate(assign, prio)` → fitness dari ESTIMASI (gratis, tidak memakai FE). Rumusnya sama
  dengan oracle, tetapi memakai est_length sehingga hanya perkiraan.
- Log/debug tulis ke stderr (print(..., file=sys.stderr)). stdout dipakai protokol.
- Jika solve() melempar BudgetExhausted atau error, SDK mengirim solusi terbaik yang pernah dievaluasi.
"""
from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = ["run", "Problem", "Result", "BudgetExhausted"]

LATE_TOLERANCE_S = 0.05


class BudgetExhausted(Exception):
    """Budget evaluasi habis."""


@dataclass
class Result:
    fitness: float | None
    feasible: bool
    reason: str | None = None


class Problem:
    """Data publik instance (lihat Lampiran A PRD)."""

    def __init__(self, init: dict):
        inst = init["instance"]
        self.raw = inst
        self.id: str = inst["id"]
        self.family: str = inst.get("family", "")
        self.budget: int = int(init["budget"])
        self.time_limit_s: float = float(init["time_limit_s"])
        # CPU time limit (lebih ketat dari time_limit_s); bandingkan dengan time.process_time()
        self.cpu_limit_s: float = float(init.get("cpu_limit_s", self.time_limit_s / 2))
        self.seed: int = int(init["seed"])
        self.weights: dict = inst["weights"]
        self.constraints: dict = inst.get("constraints") or {}
        self.bounds: dict = inst["bounds"]
        self.vms: list[dict] = inst["vms"]
        tasks = inst["tasks"]
        self.n: int = len(tasks)
        self.m: int = len(self.vms)
        self.est_length: list[float] = [float(t["est_length_mi"]) for t in tasks]
        self.ram_req: list[int] = [int(t.get("ram_req_mb", 0)) for t in tasks]
        self.deadline: list[float] | None = (
            [float(t["deadline_s"]) for t in tasks] if tasks and "deadline_s" in tasks[0] else None
        )
        self.pes = [int(v["pes"]) for v in self.vms]
        self.mips = [float(v["mips"]) for v in self.vms]
        self.ram = [int(v["ram_mb"]) for v in self.vms]
        self.rate = [float(v["rate_per_s"]) for v in self.vms]

    def eligible(self, i: int, j: int) -> bool:
        return self.ram_req[i] <= self.ram[j]

    def eligible_vms(self, i: int) -> list[int]:
        return [j for j in range(self.m) if self.ram_req[i] <= self.ram[j]]

    def surrogate(self, assign: Sequence[int], prio: Sequence[float] | None = None) -> float:
        """Fitness dari ESTIMASI (gratis). Rumus identik dengan oracle resmi."""
        n, m = self.n, self.m
        if len(assign) != n:
            return math.inf
        for i, j in enumerate(assign):
            if not (0 <= j < m) or self.ram_req[i] > self.ram[j]:
                return math.inf
        key = prio if prio is not None else range(n)
        order = sorted(range(n), key=lambda i: (assign[i], key[i], i))
        free: dict[int, list[float]] = {}
        finish = [0.0] * n
        busy = [0.0] * m
        cost = 0.0
        for i in order:
            j = assign[i]
            et = self.est_length[i] / self.mips[j]
            f = free.setdefault(j, [0.0] * self.pes[j])
            k = f.index(min(f))
            f[k] += et
            finish[i] = f[k]
            busy[j] += et
            cost += et * self.rate[j]
        M = max(finish) if finish else 0.0
        B = [busy[j] / self.pes[j] for j in range(m)]
        meanB = sum(B) / m
        di = (max(B) - min(B)) / meanB if meanB > 0 else 0.0
        w, Mn, Cn = self.weights, self.bounds["makespan_norm"], self.bounds["cost_norm"]
        F = w["makespan"] * M / Mn + w["cost"] * cost / Cn + w["imbalance"] * di
        F += w.get("response", 0.0) * (sum(finish) / n) / Mn
        if self.deadline is not None and w.get("sla", 0.0):
            tard = sum(max(0.0, finish[i] - self.deadline[i]) for i in range(n)) / n
            late = sum(1 for i in range(n) if finish[i] - self.deadline[i] > LATE_TOLERANCE_S) / n
            F += w["sla"] * (tard / Mn + late)
        pen = 0.0
        D, Cmax = self.constraints.get("deadline_s"), self.constraints.get("cost_max")
        if D:
            pen += max(0.0, M - D) / D
        if Cmax:
            pen += max(0.0, cost - Cmax) / Cmax
        return F + w.get("lambda", 3.0) * pen


class _Evaluator:
    def __init__(self, io: "_IO", budget: int):
        self._io, self.budget, self.used = io, budget, 0
        self._next_id = 1
        self.best_fitness = math.inf
        self.best: tuple[list[int], list[float] | None] | None = None

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def __call__(self, solutions: Iterable) -> list[Result]:
        sols = [_norm(s) for s in solutions]
        if not sols:
            return []
        if self.remaining <= 0:
            raise BudgetExhausted()
        out: list[Result] = []
        for start in range(0, len(sols), 256):
            chunk = sols[start:start + 256]
            rid = self._next_id
            self._next_id += 1
            self._io.send({"type": "eval", "id": rid, "solutions": chunk})
            msg = self._io.recv()
            if msg.get("type") == "error":
                if msg.get("code") == "BUDGET_EXHAUSTED":
                    self.used = self.budget
                    raise BudgetExhausted()
                raise RuntimeError(f"harness menolak permintaan: {msg}")
            for s, r in zip(chunk, msg["results"]):
                res = Result(r.get("fitness"), bool(r.get("feasible")), r.get("reason"))
                out.append(res)
                if res.feasible and res.fitness is not None and res.fitness < self.best_fitness:
                    self.best_fitness, self.best = res.fitness, (s["assign"], s["prio"])
            self.used = self.budget - int(msg.get("remaining", self.remaining))
            if len(msg["results"]) < len(chunk):  # budget habis di tengah batch
                raise BudgetExhausted()
        return out


def _norm(s) -> dict:
    if isinstance(s, dict):
        a, p = s.get("assign"), s.get("prio")
    elif isinstance(s, (tuple, list)) and len(s) == 2 and not isinstance(s[0], (int, float)):
        a, p = s
    else:
        a, p = s, None
    a = [int(x) for x in a]
    p = None if p is None else [float(x) for x in p]
    return {"assign": a, "prio": p}


class _IO:
    def __init__(self):
        self._in = sys.stdin.buffer
        self._out = sys.stdout.buffer

    CHUNK = 16384

    def send(self, obj: dict) -> None:
        # Ditulis per 16 KB + flush: di sandbox gVisor (runsc), satu write > ±64 KB ke pipe host bisa tertahan
        # selamanya (batch evaluate besar → TLE tanpa FE). Penulisan bertahap menghindari masalah itu.
        b = (json.dumps(obj, separators=(",", ":")) + "\n").encode()
        for i in range(0, len(b), self.CHUNK):
            self._out.write(b[i:i + self.CHUNK])
            self._out.flush()

    def recv(self) -> dict:
        line = self._in.readline()
        if not line:
            raise EOFError("harness menutup koneksi")
        return json.loads(line)


def run(solve) -> None:
    """Titik masuk solver. solve(problem, evaluate, rng) → (assign, prio) | assign | dict."""
    io = _IO()
    init = io.recv()
    problem = Problem(init)
    evaluate = _Evaluator(io, problem.budget)
    rng = random.Random(problem.seed)
    final = None
    try:
        final = solve(problem, evaluate, rng)
    except BudgetExhausted:
        print("[soka_sdk] budget habis; mengirim solusi terbaik yang pernah dievaluasi", file=sys.stderr)
    except Exception as e:  # noqa: BLE001
        print(f"[soka_sdk] solve() error: {e!r}; mengirim solusi terbaik", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
    if final is None and evaluate.best is not None:
        final = evaluate.best
    if final is not None:
        io.send({"type": "final", "solution": _norm(final)})
