"""Multi-start + hill climbing berbantuan surrogate.

1. Empat schedule awal: heuristik MCT dengan urutan EDD (deadline) dan LPT (job terpanjang dulu), masing-masing
   memakai panjang estimasi dan panjang terkoreksi (koreksi galat estimasi dari tabel kalibrasi kit).
2. Penempatan keempatnya dipoles dengan surrogate inkremental (gratis, 0 FE); tiap start juga dibuat salinan yang
   urutan eksekusinya ikut dipoles. Evaluator memilih yang terbaik dari 8 kandidat (8 FE).
3. Hill climbing dengan evaluator (1 FE per langkah): kandidat yang jelas buruk menurut surrogate diveto, VM asal
   dipilih menurut bobot yang dipelajari dari umpan balik evaluator, dan jenis langkah (pindah / tukar VM) dipilih
   menurut tingkat keberhasilannya."""
import bisect
import copy
import sys
import time

from soka_sdk import BudgetExhausted, run

# Kandidat yang menurut surrogate lebih buruk dari ini tidak dikirim ke evaluator (hemat FE). Di bawah ambang ini
# galat surrogate bisa membalik tanda, jadi keputusannya diserahkan ke evaluator.
VETO = 0.003
LATE_TOL = 0.05  # task terlambat bila selesai > deadline + 0,05 s (sama dengan oracle)
# Rata-rata (panjang aktual / estimasi) untuk 20 kelompok job menurut peringkat panjangnya, dihitung dari tabel galat
# calibration.json di kit: job pendek cenderung dilebih-lebihkan (< 1), job panjang diremehkan (> 1).
INV_R = [0.713, 0.731, 0.736, 0.722, 0.764, 0.768, 0.794, 0.822, 0.896, 0.993,
         1.033, 1.100, 1.089, 1.158, 1.171, 1.302, 1.338, 1.406, 1.459, 1.539]


class Model:
    """Surrogate inkremental: rumusnya sama dengan problem.surrogate, tetapi antrean dan ringkasan tiap VM disimpan,
    sehingga efek sebuah perubahan cukup dihitung ulang di VM yang berubah, bukan menyimulasikan semua task."""

    def __init__(self, problem, length, assign, prio):
        self.pb, self.L, self.prio = problem, length, list(prio)
        self.elig = [problem.eligible_vms(i) for i in range(problem.n)]
        self.assign = list(assign)
        self.queue = [[] for _ in range(problem.m)]  # per VM: (prio, task) terurut = urutan eksekusi
        for i in sorted(range(problem.n), key=lambda i: (prio[i], i)):
            self.queue[assign[i]].append((prio[i], i))
        # prio yang dikirim ke evaluator = posisi task di antrean VM-nya (0, 1, 2, ...). Urutannya sama, tetapi
        # pesannya jauh lebih pendek: harness membaca pesan byte per byte, jadi pesan pendek = lebih banyak FE/detik.
        self.pos = [0] * problem.n
        for q in self.queue:
            self.set_pos(self.pos, q)
        self.stat = [self.vm_stat(j, q) for j, q in enumerate(self.queue)]
        self.f = self.total({})

    @staticmethod
    def set_pos(pos, queue):
        for k, (_, i) in enumerate(queue):
            pos[i] = k

    def vm_stat(self, j, queue):
        """(completion, busy, jumlah finish, tardiness, jumlah terlambat) bila VM j menjalankan `queue`."""
        dl = self.pb.deadline
        inv = 1.0 / self.pb.mips[j]
        free = [0.0] * self.pb.pes[j]
        busy = sumf = tard = 0.0
        late = 0
        for _, i in queue:
            e = self.L[i] * inv
            k = free.index(min(free))
            free[k] += e
            t = free[k]
            busy += e
            sumf += t
            if dl is not None and t > dl[i]:
                tard += t - dl[i]
                late += t - dl[i] > LATE_TOL
        return max(free), busy, sumf, tard, late

    def total(self, new):
        """Fitness bila ringkasan VM di `new` menggantikan yang sekarang."""
        pb, w = self.pb, self.pb.weights
        M = cost = sumf = tard = late = sumB = maxB = 0.0
        minB = float("inf")
        for j, s in enumerate(self.stat):
            s = new.get(j, s)
            M = max(M, s[0])
            cost += s[1] * pb.rate[j]
            B = s[1] / pb.pes[j]
            sumB += B
            maxB, minB = max(maxB, B), min(minB, B)
            sumf, tard, late = sumf + s[2], tard + s[3], late + s[4]
        n, Mn, meanB = pb.n, pb.bounds["makespan_norm"], sumB / pb.m
        F = w["makespan"] * M / Mn + w["cost"] * cost / pb.bounds["cost_norm"]
        F += w["imbalance"] * ((maxB - minB) / meanB if meanB > 0 else 0.0)
        F += w.get("response", 0.0) * sumf / n / Mn
        if pb.deadline is not None and w.get("sla", 0.0):
            F += w["sla"] * (tard / n / Mn + late / n)
        pen = 0.0
        D, Cmax = pb.constraints.get("deadline_s"), pb.constraints.get("cost_max")
        if D:
            pen += max(0.0, M - D) / D
        if Cmax:
            pen += max(0.0, cost - Cmax) / Cmax
        return F + w.get("lambda", 3.0) * pen

    def clone(self):
        """Salinan untuk dipoles terpisah: state yang berubah disalin, data masalah (pb, L, elig) dipakai bersama."""
        c = copy.copy(self)
        c.assign, c.prio, c.pos = list(self.assign), list(self.prio), list(self.pos)
        c.queue, c.stat = [list(q) for q in self.queue], list(self.stat)
        return c

    def propose(self, kind, weight, rng):
        """Satu perubahan kecil pada task dari VM j (dipilih sesuai bobot). kind 0: pindahkan ke VM lain,
        1: tukar VM-nya dengan task lain, 2: tukar urutannya dengan task lain di VM yang sama.
        Mengembalikan (fitness model, perubahan) atau None bila tidak ada yang berubah."""
        pb, a = self.pb, self.assign
        j = rng.choices(range(pb.m), weights=[weight[v] if self.queue[v] else 0 for v in range(pb.m)])[0]
        i = rng.choice(self.queue[j])[1]
        moved, reprio = {}, {}
        if kind == 0:
            moved = {i: rng.choice(self.elig[i])}
        elif kind == 1:
            t = rng.randrange(pb.n)
            if not (pb.eligible(i, a[t]) and pb.eligible(t, j)):
                return None
            moved = {i: a[t], t: j}
        else:
            t = rng.choice(self.queue[j])[1]
            reprio = {i: self.prio[t], t: self.prio[i]}
        if all(a[t] == v for t, v in moved.items()) and all(self.prio[t] == q for t, q in reprio.items()):
            return None
        new = {}
        for t in set(moved) | set(reprio):
            u, v = a[t], moved.get(t, a[t])
            for x in (u, v):
                new.setdefault(x, list(self.queue[x]))
            new[u].remove((self.prio[t], t))
            bisect.insort(new[v], (reprio.get(t, self.prio[t]), t))
        stat = {u: self.vm_stat(u, q) for u, q in new.items()}
        return self.total(stat), (moved, reprio, new, stat, j)

    def trial(self, change):
        """(assign, prio) lengkap setelah perubahan, untuk dikirim ke evaluator."""
        moved, _, new = change[:3]
        a, p = list(self.assign), list(self.pos)
        for t, v in moved.items():
            a[t] = v
        for q in new.values():
            self.set_pos(p, q)
        return a, p

    def apply(self, f, change):
        moved, reprio, new, stat, _ = change
        for t, v in moved.items():
            self.assign[t] = v
        for t, q in reprio.items():
            self.prio[t] = q
        for u in new:
            self.queue[u], self.stat[u] = new[u], stat[u]
            self.set_pos(self.pos, new[u])
        self.f = f


def corrected(est):
    """Taksiran panjang aktual: estimasi × INV_R menurut kelompok peringkat estimasinya."""
    n = len(est)
    L = [0.0] * n
    for r, i in enumerate(sorted(range(n), key=est.__getitem__)):
        L[i] = est[i] * INV_R[r * 20 // n]
    return L


def mct(problem, length, order):
    """Task dikirim satu per satu menurut `order` ke VM yang membuatnya selesai paling cepat (MCT)."""
    free = [[0.0] * problem.pes[j] for j in range(problem.m)]
    assign = [0] * problem.n
    for i in order:
        best_j, best_t = None, float("inf")
        for j in problem.eligible_vms(i):
            t = min(free[j]) + length[i] / problem.mips[j]
            if t < best_t:
                best_j, best_t = j, t
        k = free[best_j].index(min(free[best_j]))
        free[best_j][k] = best_t
        assign[i] = best_j
    return assign


def solve(problem, evaluate, rng):
    t0 = time.monotonic()

    def time_left(frac):
        """Masih di bawah frac × batas CPU time dan frac × batas wall time (server bisa sedang sibuk)?"""
        return time.process_time() < frac * problem.cpu_limit_s and time.monotonic() - t0 < frac * problem.time_limit_s

    n = problem.n
    prio = list(problem.deadline) if problem.deadline else list(range(n))
    edd = sorted(range(n), key=prio.__getitem__)
    starts = []
    for L in (problem.est_length, corrected(problem.est_length)):
        for order in (edd, sorted(range(n), key=L.__getitem__, reverse=True)):
            starts.append(Model(problem, L, mct(problem, L, order), prio))
    weight = [1.0] * problem.m

    def polish(models, kinds, frac):
        """Hill climbing murni surrogate (0 FE) untuk tiap model, bergiliran, sampai frac × CPU/wall time."""
        while time_left(frac):
            for model in models:
                for _ in range(50):
                    cand = model.propose(rng.choice(kinds), weight, rng)
                    if cand and cand[0] <= model.f:
                        model.apply(*cand)

    # Tahap 1 (0 FE): poles penempatan, lalu salinan yang urutannya ikut dipoles. Urutan hasil surrogate hanya bagus
    # bila surrogate akurat (mis. SDSC); urutan EDD lebih aman bila tidak. Evaluator yang memilih di tahap 2.
    polish(starts, (0, 1), 0.15)
    starts += [m.clone() for m in starts]
    polish(starts[4:], (2,), 0.2)

    # Tahap 2 (8 FE): evaluator memilih start terbaik; surrogate start itu (estimasi/terkoreksi) dipakai seterusnya
    res = evaluate([(m.assign, m.pos) for m in starts])
    k = min(range(len(starts)), key=lambda k: res[k].fitness)
    model, best = starts[k], res[k].fitness
    print(f"start: {[r.fitness for r in res]} -> #{k}", file=sys.stderr)

    # Tahap 3: hill climbing dengan evaluator resmi. Surrogate hanya dipakai untuk membuang kandidat yang jelas buruk,
    # bukan untuk memilih yang terbaik: di sekitar optimum surrogate, pilihannya bias ke langkah yang tak berguna.
    # VM yang bebannya berhasil dikurangi kemungkinan besar VM yang aktualnya kelebihan beban → bobotnya dinaikkan.
    tries, wins = [2, 2], [1, 1]  # per jenis langkah (pindah, tukar VM); awal 50% agar keduanya tetap dicoba
    try:
        while evaluate.remaining > 0 and time_left(0.85):
            kind = rng.choices((0, 1), weights=[w / t for w, t in zip(wins, tries)])[0]
            cand = model.propose(kind, weight, rng)
            if not cand or cand[0] > model.f + VETO:
                continue
            f_model, change = cand
            f = evaluate([model.trial(change)])[0].fitness
            j = change[4]
            weight[j] = weight[j] + 1 if f < best else max(1.0, 0.97 * weight[j])
            tries[kind] += 1
            wins[kind] += f < best
            if f <= best:  # seri (fitness dibulatkan 4 angka penting) diterima: pencarian bisa bergeser di dataran
                best = f
                model.apply(f_model, change)
    except BudgetExhausted:
        pass
    print(f"langkah berhasil/dicoba (pindah, tukar VM): {wins}/{tries}", file=sys.stderr)
    print(f"FE terpakai {evaluate.used}, fitness terbaik {best}, CPU {time.process_time():.1f}/{problem.cpu_limit_s} s",
          file=sys.stderr)
    return model.assign, model.pos


if __name__ == "__main__":
    run(solve)
