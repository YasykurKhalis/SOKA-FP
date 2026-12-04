"""Konfigurasi VM resmi (PRD §5.6): 4 tipe heterogen, sama untuk semua keluarga dataset."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VmType:
    name: str
    pes: int
    mips: float  # MIPS per PE
    ram_mb: int
    rate_per_s: float  # biaya per detik eksekusi satu task (per PE yang dipakai)
    share: float  # porsi jumlah VM


VM_TYPES: tuple[VmType, ...] = (
    VmType("SMALL", 1, 500.0, 1024, 0.02, 0.40),
    VmType("MEDIUM", 1, 1000.0, 2048, 0.05, 0.30),
    VmType("LARGE", 2, 1000.0, 4096, 0.12, 0.20),
    VmType("XLARGE", 2, 2000.0, 8192, 0.30, 0.10),
)


def type_counts(m: int) -> list[int]:
    """Bagi m VM ke tiap tipe dengan metode largest remainder; tiap tipe minimal 1 VM."""
    if m < len(VM_TYPES):
        raise ValueError(f"m harus >= {len(VM_TYPES)}")
    raw = [t.share * m for t in VM_TYPES]
    counts = [max(1, int(r)) for r in raw]
    order = sorted(range(len(raw)), key=lambda i: raw[i] - int(raw[i]), reverse=True)
    i = 0
    while sum(counts) < m:
        counts[order[i % len(order)]] += 1
        i += 1
    while sum(counts) > m:  # hanya terjadi bila pembulatan "minimal 1" berlebih
        j = max(range(len(counts)), key=lambda k: counts[k])
        counts[j] -= 1
    return counts


def make_vms(m: int) -> list[dict]:
    """Daftar VM (dict siap-JSON) dengan id 0..m-1, terurut menurut tipe."""
    vms: list[dict] = []
    for vt, c in zip(VM_TYPES, type_counts(m)):
        for _ in range(c):
            vms.append(
                {
                    "id": len(vms),
                    "type": vt.name,
                    "pes": vt.pes,
                    "mips": vt.mips,
                    "ram_mb": vt.ram_mb,
                    "rate_per_s": vt.rate_per_s,
                }
            )
    return vms


def perturb_mips(vms: list[dict], rng: np.random.Generator, pct: float) -> list[float]:
    """MIPS aktual dengan variasi ±pct (PRD §6.4c). Mengembalikan list MIPS aktual per VM."""
    return [float(round(v["mips"] * (1.0 + rng.uniform(-pct, pct)), 3)) for v in vms]
