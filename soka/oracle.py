"""Oracle fitness (PRD §5.3–5.4, §10.3).

Model eksekusi yang direplikasi dari CloudSim Plus (CloudletSchedulerSpaceShared):
- semua task tiba di t = 0, non-preemptive, masing-masing memakai 1 PE;
- di setiap VM task dieksekusi menurut ``prio`` naik (seri: id naik); default prio = id;
- task berikutnya mengambil PE VM yang paling awal kosong;
- ET_i = length_i / mips_{assign[i]} (MIPS per PE).

Fitness (diminimalkan):
    F = w_M·M/M_LB + w_C·C/C_LB + w_I·DI + w_S·SLA + λ·P
    SLA = rata-rata tardiness / M_LB + porsi task yang melewati deadline-nya
    P   = pelanggaran deadline global & plafon biaya (relatif)

``Oracle(inst, use_true=True)`` memakai panjang & MIPS aktual (penilaian resmi).
``Oracle(inst, use_true=False)`` memakai estimasi — "surrogate" yang juga bisa dibuat mahasiswa.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .instance import Instance

# Task dianggap terlambat bila selesai > deadline + toleransi ini (detik). Menyerap galat pengukuran
# verifikator CloudSim (≤ ~0,011 s) agar porsi pelanggaran SLA tidak "melompat" karena pembulatan.
LATE_TOLERANCE_S = 0.05


def round_sig(x: float, sig: int = 4) -> float:
    """Pembulatan ke `sig` angka penting (fitness yang dikirim ke solver selama run)."""
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, sig - 1 - int(math.floor(math.log10(abs(x)))))


@dataclass
class EvalResult:
    fitness: float
    feasible: bool
    metrics: dict = field(default_factory=dict)
    reason: str | None = None


class Oracle:
    def __init__(self, inst: Instance, use_true: bool = True):
        self.inst = inst
        self.n, self.m = inst.n, inst.m
        self.ids = np.arange(self.n)
        self.L = (inst.true_lengths() if use_true else inst.est_length).astype(float)
        self.mips = (inst.true_mips() if use_true else inst.mips_nominal).astype(float)
        self.pes = inst.pes
        self.rate = inst.rate
        self.elig = inst.eligible()
        w = inst.weights
        self.wM, self.wC, self.wI = w["makespan"], w["cost"], w["imbalance"]
        self.wS = w.get("sla", 0.0) if inst.deadline is not None else 0.0
        self.wR, self.lam = w.get("response", 0.0), w.get("lambda", 3.0)
        self.Mn = inst.bounds["makespan_norm"]
        self.Cn = inst.bounds["cost_norm"]
        self.D = inst.constraints.get("deadline_s")
        self.Cmax = inst.constraints.get("cost_max")
        self.dl = None if inst.deadline is None else inst.deadline.astype(float)
        self.multi_vms = [int(j) for j in np.flatnonzero(self.pes > 1)]
        self.need_finish = self.wS > 0 or self.wR > 0
        self.evals = 0

    # ------------------------------------------------------------------ validasi
    def check(self, assign, prio=None) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
        try:
            a = np.asarray(assign)
        except Exception:  # noqa: BLE001
            return None, None, "assign tidak dapat dibaca"
        if a.shape != (self.n,):
            return None, None, f"panjang assign {a.shape} != ({self.n},)"
        if not np.issubdtype(a.dtype, np.integer):
            if not np.all(np.mod(a, 1) == 0):
                return None, None, "assign harus bilangan bulat"
            a = a.astype(np.int64)
        if a.min() < 0 or a.max() >= self.m:
            return None, None, "indeks VM di luar rentang"
        if not np.all(self.elig[self.ids, a]):
            bad = int(np.flatnonzero(~self.elig[self.ids, a])[0])
            return None, None, f"task {bad} melanggar constraint RAM pada VM {int(a[bad])}"
        p = None
        if prio is not None:
            p = np.asarray(prio, dtype=float)
            if p.shape != (self.n,) or not np.all(np.isfinite(p)):
                return None, None, "prio harus n bilangan real hingga"
        return a.astype(np.int64, copy=False), p, None

    # ------------------------------------------------------------------ simulasi
    def _order(self, a: np.ndarray, p: np.ndarray | None) -> np.ndarray:
        """Urutan global: VM naik, lalu prio naik, lalu id naik."""
        return np.lexsort((self.ids, self.ids if p is None else p, a))

    def finish_times(self, a: np.ndarray, p: np.ndarray | None, et: np.ndarray) -> np.ndarray:
        """Waktu selesai per task. VM 1-PE tervektorisasi (cumsum per segmen); VM multi-PE via loop."""
        order = self._order(a, p)
        a_s, et_s = a[order], et[order]
        new_seg = np.empty(self.n, dtype=bool)
        new_seg[0] = True
        new_seg[1:] = a_s[1:] != a_s[:-1]
        cs = np.cumsum(et_s)
        starts = np.flatnonzero(new_seg)
        seg = np.cumsum(new_seg) - 1
        fin_s = cs - (cs[starts] - et_s[starts])[seg]
        if self.multi_vms:
            seg_vm = a_s[starts]
            ends = np.r_[starts[1:], self.n]
            for s0, s1, j in zip(starts.tolist(), ends.tolist(), seg_vm.tolist()):
                k = int(self.pes[j])
                if k == 1:
                    continue
                f = [0.0] * k
                for pos in range(s0, s1):
                    x = f.index(min(f))
                    f[x] += et_s[pos]
                    fin_s[pos] = f[x]
        fin = np.empty(self.n)
        fin[order] = fin_s
        return fin

    def completion_times(self, a: np.ndarray, p: np.ndarray | None, et: np.ndarray) -> np.ndarray:
        """Waktu selesai tiap VM (C_j) tanpa finish per task (jalur cepat bila SLA tak dipakai)."""
        C = np.bincount(a, weights=et, minlength=self.m)
        for j in self.multi_vms:
            idx = np.flatnonzero(a == j)
            if idx.size == 0:
                continue
            if p is not None and idx.size > 1:
                idx = idx[np.argsort(p[idx], kind="stable")]
            f = [0.0] * int(self.pes[j])
            for e in et[idx].tolist():
                x = f.index(min(f))
                f[x] += e
            C[j] = max(f)
        return C

    def schedule(self, a: np.ndarray, p: np.ndarray | None, et: np.ndarray):
        """Jadwal lengkap: start, finish, dan indeks PE per task (untuk Gantt & verifikasi)."""
        start = np.zeros(self.n)
        finish = np.zeros(self.n)
        pe_of = np.zeros(self.n, dtype=np.int64)
        order = self._order(a, p)
        f_by_vm: dict[int, list[float]] = {}
        for i in order.tolist():
            j = int(a[i])
            f = f_by_vm.setdefault(j, [0.0] * int(self.pes[j]))
            k = f.index(min(f))
            start[i] = f[k]
            f[k] += et[i]
            finish[i] = f[k]
            pe_of[i] = k
        return start, finish, pe_of

    # ------------------------------------------------------------------ komposisi fitness
    def compose(self, M: float, cost: float, B: np.ndarray, finish: np.ndarray | None) -> tuple[float, dict]:
        """Fitness dari besaran hasil simulasi. Dipakai oracle DAN verifikator CloudSim (rumus tunggal)."""
        meanB = float(B.mean())
        DI = float((B.max() - B.min()) / meanB) if meanB > 0 else 0.0
        F = self.wM * M / self.Mn + self.wC * cost / self.Cn + self.wI * DI
        metrics: dict = {"makespan": float(M), "cost": float(cost), "di": DI}
        if finish is not None:
            rt = float(finish.mean())
            metrics["avg_rt"] = rt
            F += self.wR * rt / self.Mn
            if self.dl is not None:
                lateness = finish - self.dl
                tard = np.maximum(0.0, lateness)
                late = lateness > LATE_TOLERANCE_S
                sla = float(tard.mean() / self.Mn + late.mean())
                metrics.update({"sla": sla, "sla_violations": int(late.sum()),
                                "avg_tardiness": float(tard.mean())})
                F += self.wS * sla
        pen = 0.0
        if self.D:
            pen += max(0.0, M - self.D) / self.D
        if self.Cmax:
            pen += max(0.0, cost - self.Cmax) / self.Cmax
        F += self.lam * pen
        metrics["penalty"] = pen
        return float(F), metrics

    # ------------------------------------------------------------------ evaluasi
    def evaluate(self, assign, prio=None, detail: bool = False, count: bool = True) -> EvalResult:
        if count:
            self.evals += 1
        a, p, reason = self.check(assign, prio)
        if reason:
            return EvalResult(math.inf, False, {}, reason)
        et = self.L / self.mips[a]
        finish = None
        if detail:
            start, finish, pe_of = self.schedule(a, p, et)
        elif self.need_finish:
            finish = self.finish_times(a, p, et)
        if finish is not None:
            C = np.zeros(self.m)
            np.maximum.at(C, a, finish)
        else:
            C = self.completion_times(a, p, et)
        M = float(C.max())
        cost = float(np.sum(et * self.rate[a]))
        B = np.bincount(a, weights=et, minlength=self.m) / self.pes
        F, metrics = self.compose(M, cost, B, finish)
        if detail:
            metrics.update(
                {
                    "ru": float(B.sum() / (self.m * M)) if M > 0 else 0.0,
                    "throughput": self.n / M if M > 0 else 0.0,
                    "vm_busy": B.tolist(),
                    "vm_completion": C.tolist(),
                    "deadline_ok": (self.D is None) or M <= self.D,
                    "cost_ok": (self.Cmax is None) or cost <= self.Cmax,
                    "start": start.tolist(),
                    "finish": finish.tolist(),
                    "pe": pe_of.tolist(),
                }
            )
        return EvalResult(F, True, metrics, None)

    def fitness(self, assign, prio=None) -> float:
        return self.evaluate(assign, prio).fitness


class BudgetedOracle:
    """Oracle dengan penghitung budget + pencatat best-so-far & checkpoint (PRD §5.5, §7.2).

    Dipakai baseline (mis. GA referensi) agar diperlakukan sama seperti solver mahasiswa.
    """

    CHECKPOINTS = (0.10, 0.25, 0.50, 1.00)

    def __init__(self, inst: Instance, budget: int):
        self.oracle = Oracle(inst, use_true=True)
        self.budget = int(budget)
        self.used = 0
        self.best_f = math.inf
        self.best: tuple[np.ndarray, np.ndarray | None] | None = None
        self.trace: list[tuple[int, float]] = []
        self.checkpoints: dict[str, float] = {}

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def __call__(self, assign, prio=None) -> float:
        if self.used >= self.budget:
            raise BudgetExhausted()
        self.used += 1
        r = self.oracle.evaluate(assign, prio, count=False)
        if r.fitness < self.best_f:
            self.best_f = r.fitness
            self.best = (np.array(assign, dtype=np.int64), None if prio is None else np.array(prio, float))
            self.trace.append((self.used, r.fitness))
        for c in self.CHECKPOINTS:
            key = f"{int(c * 100)}%"
            if key not in self.checkpoints and self.used >= math.ceil(c * self.budget):
                self.checkpoints[key] = self.best_f
        return round_sig(r.fitness)

    def finalize(self) -> None:
        for c in self.CHECKPOINTS:
            self.checkpoints.setdefault(f"{int(c * 100)}%", self.best_f)


class BudgetExhausted(Exception):
    pass
