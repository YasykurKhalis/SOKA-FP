"""Model instance (PRD §5, Lampiran A).

Satu instance terdiri dari dua berkas:
- ``<id>.json``        : data publik (VM, est_length, ram_req, bobot, constraint, limits).
- ``<id>.oracle.json`` : data rahasia yang hanya dibaca oracle/CloudSim (length aktual,
                          MIPS aktual VM bila ada variasi tersembunyi).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# PRD §5.4 (v0.3): SLA per-task deadline ditambahkan sebagai sumber kesulitan kombinatorial
DEFAULT_WEIGHTS = {"makespan": 0.35, "cost": 0.25, "imbalance": 0.10, "sla": 0.30, "response": 0.0, "lambda": 3.0}

BUDGET_FACTOR = {"tight": 5, "normal": 20}


def size_class(n: int) -> str:
    return "small" if n <= 300 else ("medium" if n <= 700 else "large")


LIMITS_BY_SIZE = {
    "small": {"cpu_time_limit_s": 15, "mem_mb": 512},
    "medium": {"cpu_time_limit_s": 25, "mem_mb": 512},
    "large": {"cpu_time_limit_s": 40, "mem_mb": 1024},
}


def make_limits(n: int, tier: str) -> dict:
    sc = size_class(n)
    lim = dict(LIMITS_BY_SIZE[sc])
    lim.update(
        {
            "size_class": sc,
            "budget_tier": tier,
            "budget_fe": BUDGET_FACTOR[tier] * n,
            "wall_time_limit_s": 2 * lim["cpu_time_limit_s"],
            "max_batch": 256,
        }
    )
    return lim


@dataclass
class Instance:
    id: str
    family: str
    vms: list[dict]
    est_length: np.ndarray  # MI, terlihat mahasiswa
    ram_req: np.ndarray  # MB
    length: np.ndarray | None = None  # MI aktual (rahasia)
    mips_actual: np.ndarray | None = None  # MIPS aktual per VM (rahasia, opsional)
    deadline: np.ndarray | None = None  # deadline SLA per task (detik sejak t=0), publik
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    constraints: dict = field(default_factory=lambda: {"deadline_s": None, "cost_max": None})
    limits: dict = field(default_factory=dict)
    info_mode: str = "estimated"
    bounds: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    version: int = 1

    # ---- turunan ----
    @property
    def n(self) -> int:
        return int(self.est_length.shape[0])

    @property
    def m(self) -> int:
        return len(self.vms)

    @property
    def pes(self) -> np.ndarray:
        return np.array([v["pes"] for v in self.vms], dtype=np.int64)

    @property
    def mips_nominal(self) -> np.ndarray:
        return np.array([v["mips"] for v in self.vms], dtype=float)

    @property
    def ram(self) -> np.ndarray:
        return np.array([v["ram_mb"] for v in self.vms], dtype=np.int64)

    @property
    def rate(self) -> np.ndarray:
        return np.array([v["rate_per_s"] for v in self.vms], dtype=float)

    def true_lengths(self) -> np.ndarray:
        if self.length is None:
            raise ValueError(f"Instance {self.id}: berkas oracle tidak dimuat")
        return self.length

    def true_mips(self) -> np.ndarray:
        return self.mips_actual if self.mips_actual is not None else self.mips_nominal

    def eligible(self) -> np.ndarray:
        """Matriks boolean n×m: task i boleh dijalankan di VM j (ram_req ≤ ram)."""
        return self.ram_req[:, None] <= self.ram[None, :]

    def compute_bounds(self) -> dict:
        """Konstanta normalisasi (PRD §5.3) dari est_length agar tidak membocorkan data aktual."""
        L = self.est_length.astype(float)
        cap = float(np.sum(self.pes * self.mips_nominal))
        mk_lb = max(L.sum() / cap, L.max() / self.mips_nominal.max())
        elig = self.eligible()
        cost_per_mi = np.where(elig, (self.rate / self.mips_nominal)[None, :], np.inf)
        cost_lb = float(np.sum(L * cost_per_mi.min(axis=1)))
        self.bounds = {"makespan_norm": round(float(mk_lb), 6), "cost_norm": round(cost_lb, 6)}
        return self.bounds

    # ---- serialisasi ----
    def public_dict(self, extra: dict | None = None) -> dict[str, Any]:
        d = {
            "id": self.id,
            "version": self.version,
            "family": self.family,
            "info_mode": self.info_mode,
            "weights": self.weights,
            "constraints": self.constraints,
            "vms": self.vms,
            "tasks": [self._task_dict(i) for i in range(self.n)],
            "bounds": self.bounds,
            "limits": self.limits,
            "meta": self.meta,
        }
        if extra:
            d.update(extra)
        return d

    def _task_dict(self, i: int) -> dict:
        t = {"id": i, "est_length_mi": int(self.est_length[i]), "ram_req_mb": int(self.ram_req[i])}
        if self.deadline is not None:
            t["deadline_s"] = round(float(self.deadline[i]), 3)
        return t

    def oracle_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "length_mi": [int(x) for x in self.true_lengths()]}
        if self.mips_actual is not None:
            d["vm_mips_actual"] = [float(x) for x in self.mips_actual]
        return d

    def save(self, directory: Path, extra: dict | None = None) -> tuple[Path, Path]:
        directory.mkdir(parents=True, exist_ok=True)
        pub = directory / f"{self.id}.json"
        orc = directory / f"{self.id}.oracle.json"
        pub.write_text(json.dumps(self.public_dict(extra), separators=(",", ":")))
        orc.write_text(json.dumps(self.oracle_dict(), separators=(",", ":")))
        return pub, orc

    @classmethod
    def load(cls, public_path: Path | str, oracle_path: Path | str | None = None) -> "Instance":
        public_path = Path(public_path)
        d = json.loads(public_path.read_text())
        tasks = d["tasks"]
        inst = cls(
            id=d["id"],
            family=d.get("family", "?"),
            vms=d["vms"],
            est_length=np.array([t["est_length_mi"] for t in tasks], dtype=np.int64),
            ram_req=np.array([t.get("ram_req_mb", 0) for t in tasks], dtype=np.int64),
            deadline=(np.array([t["deadline_s"] for t in tasks], dtype=float)
                      if tasks and "deadline_s" in tasks[0] else None),
            weights={**DEFAULT_WEIGHTS, **d.get("weights", {})},
            constraints=d.get("constraints", {"deadline_s": None, "cost_max": None}),
            limits=d.get("limits", {}),
            info_mode=d.get("info_mode", "estimated"),
            bounds=d.get("bounds", {}),
            meta=d.get("meta", {}),
            version=d.get("version", 1),
        )
        if oracle_path is None:
            cand = public_path.with_name(public_path.stem + ".oracle.json")
            oracle_path = cand if cand.exists() else None
        if oracle_path is not None:
            o = json.loads(Path(oracle_path).read_text())
            inst.length = np.array(o["length_mi"], dtype=np.int64)
            if "vm_mips_actual" in o:
                inst.mips_actual = np.array(o["vm_mips_actual"], dtype=float)
        if not inst.bounds:
            inst.compute_bounds()
        return inst
