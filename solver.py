import bisect
import copy
import sys
import time

from soka_sdk import BudgetExhausted, run

VETO = 0.003
LATE_TOL = 0.05
INV_R = [0.713, 0.731, 0.736, 0.722, 0.764, 0.768, 0.794, 0.822, 0.896, 0.993,
         1.033, 1.100, 1.089, 1.158, 1.171, 1.302, 1.338, 1.406, 1.459, 1.539]


class Model:

    def __init__(self, problem, length, assign, prio):
        self.pb, self.L, self.prio = problem, length, list(prio)
        self.elig = [problem.eligible_vms(i) for i in range(problem.n)]
        self.assign = list(assign)
        self.queue = [[] for _ in range(problem.m)]
        for i in sorted(range(problem.n), key=lambda i: (prio[i], i)):
            self.queue[assign[i]].append((prio[i], i))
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
        c = copy.copy(self)
        c.assign, c.prio, c.pos = list(self.assign), list(self.prio), list(self.pos)
        c.queue, c.stat = [list(q) for q in self.queue], list(self.stat)
        return c

    def propose(self, kind, weight, rng):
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
    n = len(est)
    L = [0.0] * n
    for r, i in enumerate(sorted(range(n), key=est.__getitem__)):
        L[i] = est[i] * INV_R[r * 20 // n]
    return L


def mct(problem, length, order):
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
        while time_left(frac):
            for model in models:
                for _ in range(50):
                    cand = model.propose(rng.choice(kinds), weight, rng)
                    if cand and cand[0] <= model.f:
                        model.apply(*cand)

    polish(starts, (0, 1), 0.15)
    starts += [m.clone() for m in starts]
    polish(starts[4:], (2,), 0.2)

    res = evaluate([(m.assign, m.pos) for m in starts])
    k = min(range(len(starts)), key=lambda k: res[k].fitness)
    model, best = starts[k], res[k].fitness
    print(f"start: {[r.fitness for r in res]} -> #{k}", file=sys.stderr)

    tries, wins = [2, 2], [1, 1] 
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
            if f <= best:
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
