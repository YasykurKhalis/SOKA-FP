"""Harness tepercaya (PRD §6.2, §6.4): menjalankan solver mahasiswa dan menghitung budget evaluasi.

Harness berjalan DI LUAR kendali kode mahasiswa. Solver hanya bisa mendapatkan fitness lewat
protokol JSON Lines di stdin/stdout:

    harness → solver : {"type":"init","instance":{...publik...},"budget":B,"time_limit_s":T,"seed":S}
    solver  → harness: {"type":"eval","id":k,"solutions":[{"assign":[...],"prio":[...]}, ...]}
    harness → solver : {"type":"result","id":k,"results":[{"fitness":f,"feasible":true}],"remaining":R}
    solver  → harness: {"type":"final","solution":{"assign":[...],"prio":[...]}}

Aturan: 1 solusi = 1 FE (duplikat tetap dihitung); fitness dibulatkan 4 angka penting; budget habis →
{"type":"error","code":"BUDGET_EXHAUSTED"} lalu solver diberi 2 s untuk mengirim final. Bila solver
crash / timeout / tanpa final, solusi terbaik yang pernah dievaluasi dipakai (anytime).
"""
from __future__ import annotations

import json
import math
import os
import queue
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .instance import Instance
from .oracle import Oracle, round_sig

MAX_LINE_BYTES = 64 * 1024 * 1024
STDERR_KEEP = 64 * 1024
FINAL_GRACE_S = 2.0
CHECKPOINTS = (0.10, 0.25, 0.50, 1.00)


@dataclass
class RunResult:
    status: str  # OK | TLE | RE | INVALID | PROTOCOL
    fe_used: int
    wall_s: float
    fitness: float  # fitness resmi (oracle, data aktual) dari solusi final
    feasible: bool
    final: dict | None  # {"assign": [...], "prio": [...]|None}
    final_source: str  # "final" | "best_evaluated" | "none"
    metrics: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)  # [(fe, best_fitness)]
    checkpoints: dict = field(default_factory=dict)
    stderr_tail: str = ""
    message: str = ""

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        if not math.isfinite(d["fitness"]):
            d["fitness"] = None
        return d


class _Budget:
    def __init__(self, oracle: Oracle, budget: int):
        self.o, self.budget, self.used = oracle, budget, 0
        self.best_f = math.inf
        self.best: dict | None = None
        self.trace: list[tuple[int, float]] = []
        self.checkpoints: dict[str, float] = {}

    def eval_one(self, sol: dict) -> dict:
        self.used += 1
        a, p = sol.get("assign"), sol.get("prio")
        r = self.o.evaluate(a, p, count=False)
        if r.feasible and r.fitness < self.best_f:
            self.best_f = r.fitness
            self.best = {"assign": list(map(int, a)), "prio": None if p is None else list(map(float, p))}
            self.trace.append((self.used, r.fitness))
        for c in CHECKPOINTS:
            key = f"{int(c * 100)}%"
            if key not in self.checkpoints and self.used >= math.ceil(c * self.budget):
                self.checkpoints[key] = self.best_f
        out = {"fitness": round_sig(r.fitness) if r.feasible else None, "feasible": r.feasible}
        if not r.feasible:
            out["reason"] = r.reason
        return out


def _reader(stream, q: queue.Queue) -> None:
    try:
        for line in iter(stream.readline, b""):
            q.put(line)
    finally:
        q.put(None)


def _stderr_reader(stream, buf: list) -> None:
    total = 0
    for chunk in iter(lambda: stream.read(4096), b""):
        buf.append(chunk)
        total += len(chunk)
        while total > STDERR_KEEP and len(buf) > 1:
            total -= len(buf.pop(0))


def run_solver(
    argv: list[str],
    inst: Instance,
    seed: int,
    budget: int | None = None,
    time_limit_s: float | None = None,
    cwd: str | Path | None = None,
    env: dict | None = None,
    preexec_fn=None,
    max_batch: int | None = None,
) -> RunResult:
    """Jalankan satu solver (argv) terhadap satu instance & seed. Instance harus memuat data oracle."""
    budget = int(budget if budget is not None else inst.limits.get("budget_fe", 20 * inst.n))
    wall_limit = float(time_limit_s if time_limit_s is not None else inst.limits.get("wall_time_limit_s", 60))
    max_batch = int(max_batch or inst.limits.get("max_batch", 256))
    oracle = Oracle(inst, use_true=True)
    B = _Budget(oracle, budget)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=cwd, env=env, preexec_fn=preexec_fn, bufsize=0,
    )
    lines: queue.Queue = queue.Queue()
    err_buf: list[bytes] = []
    threading.Thread(target=_reader, args=(proc.stdout, lines), daemon=True).start()
    threading.Thread(target=_stderr_reader, args=(proc.stderr, err_buf), daemon=True).start()

    def send(obj) -> bool:
        try:
            proc.stdin.write((json.dumps(obj, separators=(",", ":")) + "\n").encode())
            proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    status, message, final, final_source = "OK", "", None, "none"
    pub = inst.public_dict()
    pub.pop("meta", None)
    cpu_limit = float(inst.limits.get("cpu_time_limit_s", wall_limit / 2))
    send({"type": "init", "instance": pub, "budget": budget, "time_limit_s": wall_limit, "cpu_limit_s": cpu_limit,
          "seed": int(seed)})
    exhausted_at = None
    try:
        while True:
            now = time.monotonic()
            deadline = t0 + wall_limit
            if exhausted_at is not None:
                deadline = min(deadline, exhausted_at + FINAL_GRACE_S)
            if now >= deadline:
                status = "TLE" if exhausted_at is None else "OK"
                message = "batas waktu habis" if exhausted_at is None else "budget habis, final tidak dikirim"
                break
            try:
                raw = lines.get(timeout=min(0.5, deadline - now))
            except queue.Empty:
                if proc.poll() is not None and lines.empty():
                    status, message = _exit_status(proc.returncode, "proses selesai tanpa final")
                    break
                continue
            if raw is None:
                rc = proc.wait(timeout=5)
                status, message = _exit_status(rc, "stdout ditutup tanpa final")
                break
            if len(raw) > MAX_LINE_BYTES:
                status, message = "PROTOCOL", "baris protokol terlalu besar"
                break
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                status, message = "PROTOCOL", "stdout bukan JSON (gunakan stderr untuk log)"
                break
            kind = msg.get("type") if isinstance(msg, dict) else None
            if kind == "eval":
                sols = msg.get("solutions") or []
                if not isinstance(sols, list) or not sols:
                    send({"type": "error", "id": msg.get("id"), "code": "BAD_REQUEST"})
                    continue
                if len(sols) > max_batch:
                    send({"type": "error", "id": msg.get("id"), "code": "BATCH_TOO_LARGE", "max_batch": max_batch})
                    continue
                if B.used >= budget:
                    send({"type": "error", "id": msg.get("id"), "code": "BUDGET_EXHAUSTED"})
                    exhausted_at = exhausted_at or time.monotonic()
                    continue
                take = sols[: budget - B.used]
                results = [B.eval_one(s if isinstance(s, dict) else {}) for s in take]
                send({"type": "result", "id": msg.get("id"), "results": results, "remaining": budget - B.used})
                if B.used >= budget and exhausted_at is None:
                    exhausted_at = time.monotonic()
            elif kind == "final":
                final = msg.get("solution")
                final_source = "final"
                break
            else:
                send({"type": "error", "code": "UNKNOWN_MESSAGE"})
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    wall = time.monotonic() - t0

    # solusi yang dinilai: final valid → final; selain itu best-so-far
    res = None
    if final is not None:
        a, p = (final or {}).get("assign"), (final or {}).get("prio")
        res = oracle.evaluate(a, p, detail=True, count=False) if a is not None else None
        if res is None or not res.feasible:
            message = (message + "; " if message else "") + "final tidak valid: " + (res.reason if res else "tanpa assign")
            final, final_source, res = None, "none", None
    if res is None and B.best is not None:
        final, final_source = B.best, "best_evaluated"
        res = oracle.evaluate(final["assign"], final["prio"], detail=True, count=False)
    for c in CHECKPOINTS:  # checkpoint yang belum tercapai = solusi terbaik/final
        B.checkpoints.setdefault(f"{int(c * 100)}%", min(B.best_f, res.fitness) if res else B.best_f)
    if res is None:
        status = "INVALID" if status == "OK" else status
        fitness, feasible, metrics = math.inf, False, {}
    else:
        fitness, feasible = res.fitness, True
        metrics = {k: v for k, v in res.metrics.items() if k not in ("start", "finish", "pe")}
        metrics["schedule"] = {"start": res.metrics["start"], "finish": res.metrics["finish"],
                               "pe": res.metrics["pe"], "assign": list(map(int, final["assign"]))}
        if final_source == "final" and res.fitness < B.best_f:
            B.trace.append((B.used, res.fitness))
    return RunResult(
        status=status, fe_used=B.used, wall_s=round(wall, 3), fitness=fitness, feasible=feasible,
        final=final, final_source=final_source, metrics=metrics, trace=B.trace, checkpoints=B.checkpoints,
        stderr_tail=b"".join(err_buf)[-STDERR_KEEP:].decode("utf-8", "replace"), message=message,
    )


# ----------------------------------------------------------------------------- sandbox
def _exit_status(rc: int | None, ok_msg: str) -> tuple[str, str]:
    """Kode keluar proses solver → (status, pesan). SIGXCPU (lokal: -24, docker: 152) = CPU time limit → TLE."""
    if not rc:
        return "OK", ok_msg
    if rc in (-signal.SIGXCPU, 128 + signal.SIGXCPU):
        return "TLE", "CPU time limit habis (schedule terbaik yang sudah dievaluasi dipakai)"
    if rc in (-signal.SIGKILL, 128 + signal.SIGKILL):
        return "RE", "proses dihentikan paksa (SIGKILL): CPU time atau memori habis"
    return "RE", f"proses keluar dengan kode {rc}"


def local_preexec(cpu_s: int, mem_mb: int):
    """Batas sumber daya untuk sandbox LOKAL (pengembangan). BUKAN isolasi keamanan."""
    def _fn():
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 2**20, mem_mb * 2**20))
        except (ValueError, OSError):  # macOS tidak mendukung RLIMIT_AS
            pass
        os.setsid()
    return _fn


def solver_argv(language: str, entry: str, sandbox: str, workdir: Path, image: str | None,
                cpu_s: int, mem_mb: int) -> tuple[list[str], dict | None, object | None]:
    """Perintah untuk menjalankan solver. sandbox='docker' (produksi, gVisor) atau 'local' (dev)."""
    if language != "python":
        raise ValueError(f"bahasa belum didukung: {language}")
    if sandbox == "docker":
        runtime = os.environ.get("SOKA_DOCKER_RUNTIME", "runsc")
        argv = [
            "docker", "run", "--rm", "-i", "--network", "none", "--runtime", runtime,
            "--read-only", "--tmpfs", "/tmp:size=64m", "--cpus", "1", "--memory", f"{mem_mb}m",
            "--memory-swap", f"{mem_mb}m", "--pids-limit", "128", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--user", "65534:65534",
            "--ulimit", f"cpu={cpu_s}:{cpu_s + 1}",
            "-v", f"{workdir}:/work:ro", "-w", "/work", image or "soka-py:3.12",
            "python", "-E", "-s", "-u", entry,  # -E/-s: abaikan env & user-site; dir skrip tetap di sys.path (soka_sdk)
        ]
        return argv, None, None
    if sandbox == "local":
        import sys
        env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "PYTHONPATH": str(workdir)}
        return [sys.executable, "-u", entry], env, local_preexec(cpu_s, mem_mb)
    raise ValueError(f"sandbox tidak dikenal: {sandbox}")


def jsonable(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    raise TypeError(type(x))
