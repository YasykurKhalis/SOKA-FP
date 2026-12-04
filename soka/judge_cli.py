"""CLI juri lokal (dibagikan ke mahasiswa): perilaku identik dengan server untuk instance publik.

    soka-judge run solver.py --instance P-G-T.json [--seed 1] [--sdk path/soka_sdk.py]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from .harness import run_solver, solver_argv
from .instance import Instance
from .scoring import compliance, quality, violation_measure


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="soka-judge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("solver")
    r.add_argument("--instance", required=True, help="berkas instance publik (.oracle.json di sebelahnya)")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--sdk", default=None, help="lokasi soka_sdk.py (default: cari di sebelah solver)")
    r.add_argument("--json", action="store_true", help="cetak hasil lengkap sebagai JSON")
    a = ap.parse_args(argv)
    inst = Instance.load(a.instance)
    if inst.length is None:
        sys.exit("berkas .oracle.json tidak ditemukan di sebelah instance")
    solver = Path(a.solver).resolve()
    with tempfile.TemporaryDirectory() as td:
        wd = Path(td)
        for f in solver.parent.glob("*.py"):
            shutil.copy(f, wd / f.name)
        sdk = Path(a.sdk) if a.sdk else next((p for p in (solver.parent / "soka_sdk.py",
                                                            Path(__file__).resolve().parents[2] / "sdk" / "soka_sdk.py")
                                              if p.exists()), None)
        if sdk:
            shutil.copy(sdk, wd / "soka_sdk.py")
        lim = inst.limits
        cmd, env, pre = solver_argv("python", solver.name, "local", wd, None,
                                    int(lim.get("cpu_time_limit_s", 30)), int(lim.get("mem_mb", 1024)))
        res = run_solver(cmd, inst, a.seed, cwd=wd, env=env, preexec_fn=pre)
    out = res.to_dict()
    out["metrics"].pop("schedule", None)
    if a.json:
        print(json.dumps(out, indent=1, default=str))
        return
    print(f"status={res.status}  FE={res.fe_used}/{lim.get('budget_fe')}  wall time={res.wall_s}s  final={res.final_source}")
    print(f"fitness={res.fitness:.6g}  " + "  ".join(f"{k}={v:.6g}" for k, v in res.metrics.items()
                                                    if isinstance(v, (int, float))))
    print("checkpoint (best fitness saat budget terpakai):", {k: round(v, 5) for k, v in res.checkpoints.items()})
    pub = json.loads(Path(a.instance).read_text())
    anc, refs = pub.get("anchors"), pub.get("compliance_refs")
    if anc:
        print(f"Quality Q (CPMK-3)    = {quality(res.fitness, anc):.1f}   [random 10 · best heuristic 50 · GA 80 · BKS 100]")
    if refs:
        k = compliance(violation_measure(res.metrics, inst.weights.get('lambda', 3.0)) if res.feasible else None, refs)
        print(f"Compliance K (CPMK-1) = {k:.1f}   [random 0 · best heuristic 50 · paling patuh 100]")
    if res.message:
        print("catatan:", res.message)
    if res.stderr_tail:
        print("--- stderr (akhir) ---\n" + res.stderr_tail[-2000:])


if __name__ == "__main__":
    main()
