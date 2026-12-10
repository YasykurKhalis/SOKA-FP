"""TTW-SA: Tower-Tail Weighing + Twin Simulated Annealing (penimbangan menara-ekor + annealing pada twin).

Masalah utama: panjang task di instance hanya estimasi (galat sampai puluhan persen), jadi optimasi di atas estimasi
mentok. Solusinya: pakai sebagian FE untuk MENIMBANG panjang aktual tiap task, lalu optimasi di model yang akurat.

0. Start cepat (1 FE): MCT dengan panjang terkoreksi, dipoles sebentar.
1. Penimbangan (~n FE): jadwal khusus membuat satu VM lambat menjadi "menara" yang pasti tertinggi (penentu
   makespan) dan satu VM lain kosong ("lantai", B minimum tetap 0). Tiap VM sisanya memegang satu task kandidat di
   EKOR antreannya. FE dasar + 1 FE per kandidat yang dipindah ke puncak menara: karena kandidat ada di ekor, tidak
   ada task lain yang bergeser, sehingga selisih fitness hanya bergantung pada panjang kandidat itu. Panjangnya dicari
   dengan regula falsi/bagi dua pada twin, lalu semua ronde ditaksir ulang (Gauss-Seidel). Galat ~0,1% makespan.
   Task yang panjangnya paling tidak pasti ditimbang lebih dulu. Untuk family GoCJ ketidakpastian itu (dan taksiran
   panjangnya) dihitung dengan posterior Bayes: prior kelas panjang GoCJ x model galat estimasi dari calibration.json.
   Tier ketat: setelah ~0,4n FE ada optimasi sementara (checkpoint 10%); task yang belum ditimbang memakai taksiran
   terbaik yang ada (GoCJ: rata-rata posterior).
2. Simulated annealing pada twin (model berisi panjang hasil penimbangan, 0 FE) dari start MCT, hasil terbaiknya
   dinilai evaluator. Saat optimasi, SLA diberi bobot lebih besar (MU) demi komponen Compliance.
3. Hill climbing dengan evaluator untuk sisa waktu/budget: menyerap sisa galat twin."""
import bisect
import math
import sys
import time

from soka_sdk import BudgetExhausted, run

# Kandidat yang menurut twin lebih buruk dari ini tidak dikirim ke evaluator (hemat FE). Di bawah ambang ini
# galat twin bisa membalik tanda, jadi keputusannya diserahkan ke evaluator.
VETO = 0.003
# Suhu simulated annealing di twin (satuan fitness): turun geometris dari T0 ke T1
T0, T1 = 3e-4, 1e-5
# Bobot tambahan SLA saat optimasi (relatif terhadap bobot SLA di fitness). Fitness sudah memuat 0,3 x SLA, tetapi
# nilai akhir juga punya Compliance (K) yang hanya melihat SLA dan penalti: menukar sedikit makespan/biaya dengan SLA
# yang lebih rendah menaikkan K lebih banyak daripada Q yang hilang (diuji lokal 8 seed x 7 konfigurasi, rata-rata
# nilai: MU 0,6 -> 95,98; 1,0 -> 96,06; 1,5 -> 96,23).
MU = 1.5
# Di twin optimasi, deadline global dan cost cap diperketat sedikit: optimum SA jatuh tepat di batas, sehingga galat
# kecil twin bisa membuatnya melanggar di oracle (diuji 8 kasus berbatas: pelanggaran 4 -> 1).
CAP_MARGIN = 0.005
LATE_TOL = 0.05  # task terlambat bila selesai > deadline + 0,05 s (sama dengan oracle)
# Rata-rata (panjang aktual / estimasi) untuk 20 kelompok job menurut peringkat panjangnya, dihitung dari tabel galat
# calibration.json di kit: job pendek cenderung dilebih-lebihkan (< 1), job panjang diremehkan (> 1).
INV_R = [0.713, 0.731, 0.736, 0.722, 0.764, 0.768, 0.794, 0.822, 0.896, 0.993,
         1.033, 1.100, 1.089, 1.158, 1.171, 1.302, 1.338, 1.406, 1.459, 1.539]
# Simpangan baku ln(aktual / estimasi) per kelompok yang sama: seberapa tidak pasti panjang sebuah task
SD = [0.435, 0.376, 0.371, 0.377, 0.365, 0.376, 0.394, 0.377, 0.334, 0.305,
      0.326, 0.274, 0.217, 0.216, 0.199, 0.154, 0.120, 0.087, 0.056, 0.021]
# Prior panjang task GoCJ (calibration.json, gocj.classes): per kelas (porsi, kuantil 0, 10, ..., 100% panjangnya).
# Panjangnya diskret dan bercelah: tidak ada task 150-337 ribu MI maupun 337-525 ribu MI.
GOCJ = [
    (0.162, [15000, 27500, 40000, 45000, 45000, 47000, 49000, 51000, 53000, 55000, 55000]),
    (0.423, [59000, 63000, 65000, 73000, 77000, 81000, 85000, 87800, 93000, 95000, 99000]),
    (0.322, [101000, 103000, 107000, 111000, 113000, 117000, 119000, 121000, 125000, 129000, 135000]),
    (0.033, [150000, 150000, 150000, 150000, 150000, 150000, 150000, 337500, 337500, 337500, 337500]),
    (0.06, [525000, 525000, 525000, 712500, 712500, 712500, 787500, 900000, 900000, 900000, 900000]),
]
# Model galat estimasi (calibration.json, estimate_error.conditional_table): est = panjang aktual x r, dengan r diambil
# dari distribusi bin peringkat panjang aktualnya (20 bin, bin 0 = task terpendek). Isi: kuantil 0, 10, ..., 100% r.
RQ = [
    [0.756, 1.093, 1.131, 1.141, 1.152, 1.311, 1.374, 1.691, 2.088, 3.588, 4.212],
    [0.727, 1.068, 1.076, 1.084, 1.261, 1.280, 1.410, 1.639, 1.949, 2.484, 3.953],
    [0.858, 1.046, 1.053, 1.060, 1.235, 1.261, 1.449, 1.606, 1.908, 2.530, 3.864],
    [1.008, 1.020, 1.032, 1.138, 1.211, 1.304, 1.430, 1.800, 1.871, 2.719, 3.760],
    [0.796, 0.976, 0.992, 1.141, 1.170, 1.270, 1.380, 1.506, 1.787, 2.465, 3.627],
    [0.908, 0.941, 0.962, 1.106, 1.132, 1.235, 1.328, 1.554, 1.728, 2.824, 3.482],
    [0.845, 0.869, 1.000, 1.046, 1.112, 1.190, 1.323, 1.575, 1.809, 2.724, 3.273],
    [0.661, 0.838, 0.938, 1.002, 1.106, 1.199, 1.399, 1.477, 1.691, 2.449, 3.056],
    [0.684, 0.820, 0.876, 0.952, 1.038, 1.131, 1.256, 1.321, 1.445, 1.868, 2.727],
    [0.614, 0.745, 0.806, 0.877, 0.936, 1.020, 1.127, 1.171, 1.220, 1.541, 2.468],
    [0.620, 0.692, 0.754, 0.830, 0.908, 0.997, 1.049, 1.116, 1.291, 1.671, 2.199],
    [0.611, 0.701, 0.748, 0.793, 0.836, 0.892, 0.944, 1.025, 1.128, 1.417, 1.950],
    [0.628, 0.705, 0.775, 0.813, 0.919, 0.997, 1.021, 1.037, 1.052, 1.133, 1.701],
    [0.622, 0.684, 0.720, 0.765, 0.823, 0.876, 0.923, 0.963, 0.995, 1.218, 1.534],
    [0.630, 0.696, 0.729, 0.762, 0.796, 0.838, 0.876, 0.959, 1.132, 1.135, 1.311],
    [0.629, 0.654, 0.676, 0.701, 0.723, 0.755, 0.789, 0.816, 0.872, 0.985, 1.162],
    [0.630, 0.659, 0.673, 0.692, 0.712, 0.736, 0.764, 0.806, 0.828, 0.899, 1.031],
    [0.630, 0.647, 0.656, 0.669, 0.688, 0.705, 0.727, 0.735, 0.775, 0.805, 0.894],
    [0.630, 0.642, 0.651, 0.661, 0.674, 0.683, 0.692, 0.703, 0.716, 0.743, 0.789],
    [0.630, 0.636, 0.640, 0.643, 0.644, 0.645, 0.647, 0.654, 0.662, 0.673, 0.689],
]


class Model:
    """Twin inkremental: rumusnya sama dengan oracle (diuji: selisih ~1e-15 bila panjangnya benar), tetapi antrean
    dan ringkasan tiap VM disimpan, sehingga efek sebuah perubahan cukup dihitung ulang di VM yang berubah."""

    def __init__(self, problem, length, assign, prio, opt=False):
        """opt=True: twin untuk optimasi (SLA berbobot 1 + MU kali, batas global diperketat CAP_MARGIN).
        opt=False: twin untuk penimbangan, rumusnya sama persis dengan oracle."""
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
        w, bd = problem.weights, problem.bounds
        sla = w.get("sla", 0.0) if problem.deadline is not None else 0.0
        Mn = bd["makespan_norm"]
        mu = MU if opt else 0.0
        self.cap = 1.0 - CAP_MARGIN if opt else 1.0
        # koefisien tiap suku fitness, dihitung sekali
        self.k = (w["makespan"] / Mn, w["cost"] / bd["cost_norm"], w["imbalance"],
                  w.get("response", 0.0) / problem.n / Mn, sla * (1 + mu) / problem.n / Mn, sla * (1 + mu) / problem.n)
        self.stat = [self.vm_stat(j, q) for j, q in enumerate(self.queue)]
        self.refresh()
        self.f = self.total({})

    def refresh(self):
        """Jumlah global (biaya, sum B, finish, tardiness, terlambat), completion C dan B tiap VM. Dengan ini total()
        cukup menghitung VM yang berubah: langkah yang menyentuh <= 2 VM tidak butuh loop m VM."""
        pb, st = self.pb, self.stat
        self.C = [s[0] for s in st]
        self.B = [s[1] / pb.pes[j] for j, s in enumerate(st)]
        self.sums = [sum(s[1] * pb.rate[j] for j, s in enumerate(st)), sum(self.B),
                     sum(s[2] for s in st), sum(s[3] for s in st), sum(s[4] for s in st)]
        self.rank()

    def rank(self):
        """3 VM dengan completion tertinggi serta B tertinggi/terendah."""
        by_c = sorted(range(self.pb.m), key=self.C.__getitem__)
        by_b = sorted(range(self.pb.m), key=self.B.__getitem__)
        self.top, self.low_b, self.high_b = by_c[:-4:-1], by_b[:3], by_b[:-4:-1]

    @staticmethod
    def set_pos(pos, queue):
        for k, (_, i) in enumerate(queue):
            pos[i] = k

    def vm_stat(self, j, queue):
        """(completion, busy, jumlah finish, tardiness, jumlah terlambat) bila VM j menjalankan `queue`."""
        dl, L = self.pb.deadline, self.L
        inv = 1.0 / self.pb.mips[j]
        busy = sumf = tard = 0.0
        late = 0
        if self.pb.pes[j] == 1:  # satu PE: waktu selesai = jumlah berjalan (jalur cepat, hasilnya sama)
            t = 0.0
            for _, i in queue:
                t += L[i] * inv
                sumf += t
                if dl is not None and t > dl[i]:
                    tard += t - dl[i]
                    late += t - dl[i] > LATE_TOL
            return t, t, sumf, tard, late
        if self.pb.pes[j] == 2:  # dua PE: task berikutnya ke PE yang lebih dulu bebas (PE pertama bila seri)
            a = b = 0.0
            for _, i in queue:
                e = L[i] * inv
                if a <= b:
                    a += e
                    t = a
                else:
                    b += e
                    t = b
                busy += e
                sumf += t
                if dl is not None and t > dl[i]:
                    tard += t - dl[i]
                    late += t - dl[i] > LATE_TOL
            return max(a, b), busy, sumf, tard, late
        free = [0.0] * self.pb.pes[j]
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
        pb, st, C, B = self.pb, self.stat, self.C, self.B
        cost, sumB, sumf, tard, late = self.sums
        M = maxB = 0.0
        minB = float("inf")
        for j, s in new.items():
            o, b = st[j], s[1] / pb.pes[j]
            cost += (s[1] - o[1]) * pb.rate[j]
            sumB += b - B[j]
            sumf, tard, late = sumf + s[2] - o[2], tard + s[3] - o[3], late + s[4] - o[4]
            M, maxB, minB = max(M, s[0]), max(maxB, b), min(minB, b)
        for j in self.top:  # VM yang tidak berubah: cukup 3 teratas/terbawah (paling banyak 2 VM berubah per langkah)
            if j not in new:
                M = max(M, C[j])
                break
        for j in self.high_b:
            if j not in new:
                maxB = max(maxB, B[j])
                break
        for j in self.low_b:
            if j not in new:
                minB = min(minB, B[j])
                break
        kM, kC, kI, kR, kT, kL = self.k
        meanB = sumB / pb.m
        F = kM * M + kC * cost + kI * ((maxB - minB) / meanB if meanB > 0 else 0.0) + kR * sumf + kT * tard + kL * late
        pen = 0.0
        D, Cmax = pb.constraints.get("deadline_s"), pb.constraints.get("cost_max")
        if D:
            D *= self.cap
            pen += max(0.0, M - D) / D
        if Cmax:
            Cmax *= self.cap
            pen += max(0.0, cost - Cmax) / Cmax
        return F + pb.weights.get("lambda", 3.0) * pen

    def propose(self, kind, weight, rng):
        """Satu perubahan kecil pada task dari VM j (dipilih sesuai bobot). kind 0: pindahkan ke VM lain,
        1: tukar VM-nya dengan task lain, 2: tukar urutannya dengan task lain di VM yang sama.
        Mengembalikan (fitness model, perubahan) atau None bila tidak ada yang berubah."""
        pb, a = self.pb, self.assign
        if weight is None:  # semua VM sama peluangnya
            j = rng.randrange(pb.m)
            while not self.queue[j]:
                j = rng.randrange(pb.m)
        else:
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
        pb, sums = self.pb, self.sums
        for u in new:
            s, o, b = stat[u], self.stat[u], stat[u][1] / pb.pes[u]
            sums[0] += (s[1] - o[1]) * pb.rate[u]
            sums[1] += b - self.B[u]
            for k in (2, 3, 4):
                sums[k] += s[k] - o[k]
            self.queue[u], self.stat[u], self.C[u], self.B[u] = new[u], s, s[0], b
            self.set_pos(self.pos, new[u])
        self.rank()
        self.f = f


def corrected(est):
    """Taksiran panjang aktual: estimasi × INV_R menurut kelompok peringkat estimasinya."""
    n = len(est)
    L = [0.0] * n
    for r, i in enumerate(sorted(range(n), key=est.__getitem__)):
        L[i] = est[i] * INV_R[r * 20 // n]
    return L


def gocj_posterior(est, L, unc):
    """Rata-rata dan simpangan baku posterior (Bayes) panjang aktual task GoCJ: bobot tiap kemungkinan panjang x =
    prior(x) x densitas r = est / x di bin peringkat x, dibagi x (karena est = x * r). Koreksi INV_R tidak tahu bahwa
    panjang GoCJ bercelah, padahal est besar sering berarti task menengah yang dilebih-lebihkan 3-5x (diuji: total
    galat absolut 34% -> 15% dari panjang total). Task yang tidak cocok dengan kemungkinan mana pun tetap memakai L
    dan unc."""
    prior = {}
    for share, qs in GOCJ:
        for x in qs:
            prior[x] = prior.get(x, 0.0) + share / len(qs)
    xs, acc, bins = sorted(prior), 0.0, []
    for x in xs:  # bin peringkat = posisi x di distribusi prior (tengah massanya)
        bins.append(min(19, int(20 * (acc + prior[x] / 2))))
        acc += prior[x]
    post, unc = list(L), list(unc)
    for i, e in enumerate(est):
        w = []
        for x, b in zip(xs, bins):
            qs, r = RQ[b], e / x
            if qs[0] <= r <= qs[-1]:
                k = min(bisect.bisect_right(qs, r) - 1, len(qs) - 2)
                w.append(prior[x] * 0.1 / max(qs[k + 1] - qs[k], 0.01 * qs[k]) / x)  # tiap celah kuantil = 10% massa
            else:
                w.append(0.0)
        tot = sum(w)
        if tot > 0:
            post[i] = sum(a * x for a, x in zip(w, xs)) / tot
            unc[i] = math.sqrt(sum(a * (x - post[i]) ** 2 for a, x in zip(w, xs)) / tot)
    return post, unc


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


def completion(problem, v, queue, Lf):
    """Waktu selesai VM v bila menjalankan `queue` (daftar task) dengan panjang Lf."""
    free = [0.0] * problem.pes[v]
    for i in queue:
        k = free.index(min(free))
        free[k] += Lf[i] / problem.mips[v]
    return max(free)


def build_round(problem, L, p, floor, cands, known, elig):
    """Jadwal dasar satu ronde penimbangan: VM p = menara (pasti VM tertinggi), VM floor = kosong (B minimum tetap 0),
    VM lain = beban seimbang dengan tepat satu kandidat di AKHIR antreannya, sehingga memindahkan kandidat itu ke puncak
    menara tidak menggeser waktu selesai task lain. Menara dibuat cukup tinggi walau panjang yang belum ditimbang
    ternyata jauh lebih besar dari taksiran (kandidat 2x, lainnya 1,25x)."""
    n = problem.n
    homes = [v for v in range(problem.m) if v not in (p, floor)]
    cset = set(cands)
    Lf = [L[i] * (1.03 if i in known else 1.25) for i in range(n)]
    for c in cands:
        Lf[c] = 2.0 * L[c]
    pool = sorted((i for i in range(n) if i not in cset and problem.eligible(i, p)), key=lambda i: (i not in known, -L[i]))
    target = 1.3 * sum(L) / sum(problem.pes[v] * problem.mips[v] for v in homes)
    if problem.pes[p] > 1:  # menara 2-PE: hanya task yang sudah ditimbang, kedua PE disamakan tingginya
        pool = [i for i in pool if i in known]
    for _ in range(12):
        tower, pe = [], [0.0] * problem.pes[p]
        for i in pool:
            if max(pe) >= target:
                break
            tower.append(i)
            pe[pe.index(min(pe))] += L[i] * (0.98 if i in known else 0.8) / problem.mips[p]
        if len(pe) > 1:  # isi celah antar-PE dengan task kecil agar kandidat pasti menaikkan tinggi menara
            tset = set(tower)
            small = sorted((i for i in pool if i not in tset), key=L.__getitem__)
            while small and max(pe) - min(pe) > 1e-3 * problem.bounds["makespan_norm"]:
                gap = max(pe) - min(pe)
                fit = [i for i in small if L[i] / problem.mips[p] <= gap]
                if not fit:
                    break
                i = fit[-1]
                small.remove(i)
                tower.append(i)
                pe[pe.index(min(pe))] += L[i] / problem.mips[p]
        t = min(pe)
        tset = set(tower)
        free = {v: [0.0] * problem.pes[v] for v in homes}
        first = dict.fromkeys(homes, 0.0)  # kapan PE pertama VM itu bebas
        queue = {v: [] for v in homes}
        for i in sorted((i for i in range(n) if i not in tset and i not in cset), key=lambda i: -L[i]):
            v = min((v for v in elig[i] if v in free), key=lambda v: first[v] + L[i] / problem.mips[v])
            k = free[v].index(first[v])
            free[v][k] += L[i] / problem.mips[v]
            first[v] = min(free[v])
            queue[v].append(i)
        base = {v: completion(problem, v, q, Lf) for v, q in queue.items()}
        used, placed = set(), []
        for c in sorted(cands, key=lambda c: len(elig[c])):  # yang pilihannya sedikit dulu
            ok = [v for v in elig[c] if v in free and v not in used]
            if ok:
                v = min(ok, key=lambda v: base[v] + Lf[c] / problem.mips[v])
                used.add(v)
                queue[v].append(c)
                placed.append(c)
        for c in cands:  # tidak kebagian rumah: taruh di DEPAN antrean agar kandidat lain tetap di ekor
            if c not in placed:
                v = min((v for v in elig[c] if v in free), key=base.__getitem__)
                queue[v].insert(0, c)
                base[v] = completion(problem, v, queue[v], Lf)
        tall = max(completion(problem, v, q, Lf) for v, q in queue.items())
        if t >= 1.05 * tall:
            break
        target *= max(1.1, 1.05 * tall / max(t, 1e-9))
    assign, prio = [0] * n, [0.0] * n
    for v, q in queue.items():
        for k, i in enumerate(q):
            assign[i], prio[i] = v, float(k)
    for k, i in enumerate(tower):
        assign[i], prio[i] = p, float(k)
    return assign, prio, placed


def solve_round(problem, L, L0, obs):
    """Taksir ulang panjang tiap kandidat satu ronde: cari x sehingga selisih fitness model (twin) antara 'kandidat di
    puncak menara' dan 'kandidat di rumahnya' sama dengan selisih yang diukur evaluator. Panjang task lain memakai
    taksiran terbaru (Gauss-Seidel), jadi pemanggilan berulang memperhalus hasil."""
    assign, prio, p, cands, f0, fs = obs
    model = Model(problem, L, assign, prio)
    q_p = model.queue[p]
    for c, f1 in zip(cands, fs):
        h = assign[c]
        q_h = model.queue[h]
        q_h2, q_p2 = q_h[:-1], q_p + [(float(len(q_p)), c)]
        target = f1 - f0

        def gap(x):
            L[c] = x
            g0 = model.total({h: model.vm_stat(h, q_h)})
            g1 = model.total({h: model.vm_stat(h, q_h2), p: model.vm_stat(p, q_p2)})
            return g1 - g0 - target

        lo, hi = L0[c] * 0.05, L0[c] * 20.0
        glo, ghi = gap(lo), gap(hi)
        if glo >= 0 or ghi <= 0:
            L[c] = lo if glo >= 0 else hi
            continue
        for it in range(40):  # regula falsi bergantian dengan bagi dua: cepat bila linear, tetap aman bila tidak
            x = lo - glo * (hi - lo) / (ghi - glo) if it % 2 == 0 else 0.5 * (lo + hi)
            g = gap(x)
            if g < 0:
                lo, glo = x, g
            else:
                hi, ghi = x, g
            if hi - lo < 1e-6 * hi or abs(g) < 1e-9:
                break
        L[c] = x


def identify(problem, L, L0, evaluate, order, p, floor, max_fe, obs, known):
    """Timbang task dalam `order` ronde demi ronde (paling banyak max_fe FE); L diperbarui di tempat."""
    homes = len([v for v in range(problem.m) if v not in (p, floor)])
    elig = [problem.eligible_vms(i) for i in range(problem.n)]
    todo = list(order)
    while todo and max_fe > 1 and evaluate.remaining > 1:
        k = min(len(todo), homes, max_fe - 1, evaluate.remaining - 1)
        cands, todo = todo[:k], todo[k:]
        assign, prio, placed = build_round(problem, L, p, floor, cands, known, elig)
        todo = [c for c in cands if c not in placed] + todo
        if not placed:
            break
        top = float(sum(1 for i in range(problem.n) if assign[i] == p))
        sols = [(assign, prio)]
        for c in placed:
            a2, p2 = list(assign), list(prio)
            a2[c], p2[c] = p, top
            sols.append((a2, p2))
        res = evaluate(sols)
        max_fe -= len(sols)
        if any(r.fitness is None for r in res):
            break
        o = (assign, prio, p, placed, res[0].fitness, [r.fitness for r in res[1:]])
        obs.append(o)
        solve_round(problem, L, L0, o)
        known.update(placed)
    return todo


def solve(problem, evaluate, rng):
    t0 = time.monotonic()

    def time_left(frac):
        """Masih di bawah frac × batas CPU time dan frac × batas wall time (server bisa sedang sibuk)?"""
        return time.process_time() < frac * problem.cpu_limit_s and time.monotonic() - t0 < frac * problem.time_limit_s

    n, m = problem.n, problem.m
    prio = list(problem.deadline) if problem.deadline else list(range(n))
    weight = [1.0] * m
    L = corrected(problem.est_length)
    L0 = list(L)
    unc = [0.0] * n  # ketidakpastian absolut panjang tiap task: yang terbesar ditimbang lebih dulu
    for r, i in enumerate(sorted(range(n), key=problem.est_length.__getitem__)):
        unc[i] = L[i] * SD[r * 20 // n]
    # Taksiran untuk task yang belum ditimbang di optimasi sementara. Jadwal probe tetap memakai L (INV_R): margin
    # keamanan menaranya dikalibrasi untuk L itu (diuji: posterior di jadwal probe menurunkan hasil akhir GoCJ).
    Lp = L0
    if problem.family == "GoCJ":
        Lp, unc = gocj_posterior(problem.est_length, L0, unc)

    def polish(models, kinds, frac):
        """Hill climbing murni model (0 FE) untuk tiap model, bergiliran, sampai frac × CPU/wall time."""
        while time_left(frac):
            for model in models:
                for _ in range(50):
                    cand = model.propose(rng.choice(kinds), weight, rng)
                    if cand and cand[0] <= model.f:
                        model.apply(*cand)

    def anneal(secs, length):
        """Simulated annealing di twin dengan panjang task `length` (0 FE) selama `secs` detik CPU, dari start MCT
        (LPT/EDD) terbaik.
        Sengaja TIDAK mulai dari jadwal yang sudah dipoles hill climbing: itu optimum lokal, dan dengan suhu sekecil T0
        SA terjebak di sana (diuji: P-S-T twin 1,457 vs 1,432 bila mulai dari MCT).
        Suhu turun geometris T0 -> T1: awalnya langkah yang sedikit memperburuk masih diterima (keluar dari optimum
        lokal), di akhir praktis hill climbing. Mengembalikan model berisi solusi terbaik yang ditemui."""
        edd = sorted(range(n), key=prio.__getitem__)
        lpt = sorted(range(n), key=length.__getitem__, reverse=True)
        md = min((Model(problem, length, mct(problem, length, o), prio, True) for o in (lpt, edd)), key=lambda x: x.f)
        top = (md.f, list(md.assign), list(md.pos))
        start = time.process_time()
        while time.process_time() - start < secs and time_left(0.85):
            T = T0 * (T1 / T0) ** ((time.process_time() - start) / secs)
            for _ in range(100):
                cand = md.propose(rng.choice((0, 1, 2)), None, rng)
                if cand and (cand[0] <= md.f or rng.random() < math.exp((md.f - cand[0]) / T)):
                    md.apply(*cand)
                    if md.f < top[0]:
                        top = (md.f, list(md.assign), list(md.pos))
        return Model(problem, length, top[1], top[2], True)

    # Tahap 0 (1 FE): start cepat agar best-so-far sudah wajar sejak awal
    model = Model(problem, L, mct(problem, L, sorted(range(n), key=L.__getitem__, reverse=True)), prio)
    polish([model], (0, 1), 0.03)
    best = evaluate([(model.assign, model.pos)])[0].fitness
    best_sol = (list(model.assign), list(model.pos))

    # Tahap 1: penimbangan. Menara di VM 1-PE paling lambat (tiap detik eksekusi paling terasa di makespan);
    # task yang RAM-nya tidak muat di sana ditimbang di VM 1-PE paling lambat yang muat.
    one_pe = sorted((v for v in range(m) if problem.pes[v] == 1), key=lambda v: (problem.mips[v], v))
    groups = []
    if len(one_pe) >= 2:
        floor = one_pe[1]
        left = set(range(n))
        for p in sorted(range(m), key=lambda v: (problem.pes[v] > 1, problem.mips[v], v)):
            if p == floor:
                continue
            g = [i for i in left if problem.eligible(i, p)]
            if g:
                groups.append((p, sorted(g, key=lambda i: -unc[i])))
                left -= set(g)
    obs, known = [], set()
    budget_ident = int(min(1.1 * n + 40, 0.4 * evaluate.remaining))
    first = budget_ident if problem.budget >= 10 * n else int(0.4 * n)
    pending = []
    for p, order in groups:
        rest = identify(problem, L, L0, evaluate, order, p, floor, first, obs, known)
        first -= sum(len(o[3]) + 1 for o in obs if o[2] == p)
        pending.append((p, rest))
    if any(r for _, r in pending):  # tier ketat: optimasi sementara dulu agar checkpoint 10% sudah bagus
        md = anneal(0.08 * problem.cpu_limit_s, [L[i] if i in known else Lp[i] for i in range(n)])
        f = evaluate([(md.assign, md.pos)])[0].fitness
        if f <= best:
            best, best_sol = f, (list(md.assign), list(md.pos))
        left_fe = budget_ident - sum(len(o[3]) + 1 for o in obs)
        for p, rest in pending:
            identify(problem, L, L0, evaluate, rest, p, floor, left_fe, obs, known)
            left_fe = budget_ident - sum(len(o[3]) + 1 for o in obs)
    for _ in range(2):  # Gauss-Seidel: semua ronde ditaksir ulang dengan panjang terbaru (galat ronde awal ikut turun)
        for o in obs:
            solve_round(problem, L, L0, o)
    print(f"penimbangan: {len(known)}/{n} task, {sum(len(o[3]) + 1 for o in obs)} FE, CPU {time.process_time():.1f}s",
          file=sys.stderr)

    # Tahap 2: simulated annealing penuh di twin, hasilnya dinilai evaluator (best_sol tetap jadi cadangan)
    md = anneal(0.75 * problem.cpu_limit_s - time.process_time(), L)
    f = evaluate([(md.assign, md.pos)])[0].fitness
    print(f"twin: model {md.f:.4f} -> evaluator {f}", file=sys.stderr)
    if f <= best:
        best, best_sol, model = f, (list(md.assign), list(md.pos)), md
    else:
        model = Model(problem, L, *best_sol, True)

    # Tahap 3: hill climbing dengan evaluator; twin sekarang akurat, jadi veto ketat
    tries, wins = [2, 2, 2], [1, 1, 1]
    try:
        while evaluate.remaining > 0 and time_left(0.85):
            kind = rng.choices((0, 1, 2), weights=[w / t for w, t in zip(wins, tries)])[0]
            cand = model.propose(kind, weight, rng)
            if not cand or cand[0] > model.f + VETO:
                continue
            f_model, change = cand
            f = evaluate([model.trial(change)])[0].fitness
            j = change[4]
            weight[j] = weight[j] + 1 if f < best else max(1.0, 0.97 * weight[j])
            tries[kind] += 1
            wins[kind] += f < best
            if f < best or (f == best and f_model <= model.f):  # seri (pembulatan 4 angka): twin yang memutuskan
                best = f
                model.apply(f_model, change)
                best_sol = (list(model.assign), list(model.pos))
    except BudgetExhausted:
        pass
    print(f"FE terpakai {evaluate.used}, fitness terbaik {best}, CPU {time.process_time():.1f}/{problem.cpu_limit_s} s",
          file=sys.stderr)
    return best_sol


if __name__ == "__main__":
    run(solve)
