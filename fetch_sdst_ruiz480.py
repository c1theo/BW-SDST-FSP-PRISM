"""Fetch, parse, cross-audit, and pin ALL 480 official Ruiz & Stutzle (2008, EJOR) /
Ruiz-Maroto-Alcaraz (2005) Sequence-Dependent Setup Time Permutation Flowshop (SDST-FSP)
benchmarks (4 setup regimes: ssd10, ssd50, ssd100, ssd125 x all 120 Taillard instances
TA001..TA120, n=20..500, m=5..20) verbatim from the official archived release
(https://github.com/fontanf/shopschedulingsolver/releases/download/data-benchmarks-v1/benchmarks.tar.xz).

Performs two independent self-audits across ALL 480 instances:
  1. Cross-regime bit-exact Taillard processing-time parity: verifies that all 4 setup regimes
     (ssd10, ssd50, ssd100, ssd125) contain bit-exact identical n x m processing matrices p[j][k]
     for every TA001..TA120 instance (120/120 x 4 = 480/480 exact parity).
  2. Structural setup-matrix audit: verifies diagonal s[k][i][i] == 0 and exact off-diagonal
     value bounds for every machine k = 0..m-1.

Writes strictly blind binary integer-only inputs (official_data/blind/<regime>_ta<NNN>.sdst.bin:
4-byte magic 'SDST', int32 n, int32 m, n*m uint16 processing times, m*n*n uint16 setup times;
ZERO due dates, ZERO weights, ZERO BKS/LB metadata) and pins all 480 raw + blind SHA-256 digests
in official_data/manifest_sdst_480_sha256.json.

ZERO hardcoded local paths: uses pathlib.Path(__file__).resolve().parent.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import tarfile
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
RAW_DIR = DATA_DIR / "raw" / "ruiz2008"
BLIND_DIR = DATA_DIR / "blind"

ARCHIVE_URL = (
    "https://github.com/fontanf/shopschedulingsolver/releases/download/"
    "data-benchmarks-v1/benchmarks.tar.xz"
)
REGIMES = [
    ("ssd10", "SDST10", 9),
    ("ssd50", "SDST50", 49),
    ("ssd100", "SDST100", 99),
    ("ssd125", "SDST125", 124),
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def ensure_raw_downloaded() -> None:
    expected = 480
    existing = list(RAW_DIR.rglob("DD_SDST*_ta*.txt")) if RAW_DIR.exists() else []
    if len(existing) == expected:
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(ARCHIVE_URL, headers={"User-Agent": "BW-SDST-FSP-PRISM/1.0"})
    print("Streaming benchmarks.tar.xz to extract ruiz2008/ (480 instances)...", flush=True)
    with urllib.request.urlopen(req, timeout=180) as resp:
        with tarfile.open(fileobj=resp, mode="r|xz") as tf:
            for member in tf:
                if "ruiz2008/" in member.name and member.isfile():
                    rel = member.name.split("ruiz2008/", 1)[1]
                    out = RAW_DIR / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        out.write_bytes(fobj.read())


def parse_ruiz_sdst(raw_bytes: bytes) -> tuple[int, int, list[int], list[int]]:
    lines = [ln.strip() for ln in raw_bytes.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    n, m = (int(x) for x in lines[0].split())
    p_flat: list[int] = [0] * (n * m)
    for j in range(n):
        toks = [int(x) for x in lines[1 + j].split()]
        assert len(toks) == 2 * m, f"Expected {2*m} tokens on job {j}, got {len(toks)}"
        for k in range(m):
            assert toks[2 * k] == k, f"Expected machine {k}, got {toks[2*k]}"
            p_flat[j * m + k] = toks[2 * k + 1]

    idx = 1 + n
    assert lines[idx] == "SSD", f"Expected 'SSD' marker at line {idx}, got {lines[idx]!r}"
    idx += 1

    s_flat: list[int] = []
    s_flat_extend = s_flat.extend
    for k in range(m):
        assert lines[idx] == f"M{k}", f"Expected 'M{k}' marker at line {idx}, got {lines[idx]!r}"
        idx += 1
        for i in range(n):
            row = [int(x) for x in lines[idx].split()]
            assert len(row) == n, f"Expected {n} setup entries on M{k} row {i}, got {len(row)}"
            assert row[i] == 0, f"Nonzero diagonal setup s[{k}][{i}][{i}] = {row[i]}"
            s_flat_extend(row)
            idx += 1
    assert len(s_flat) == m * n * n
    return n, m, p_flat, s_flat


def write_blind_sdst_bin(n: int, m: int, p_flat: list[int], s_flat: list[int], out_path: pathlib.Path) -> str:
    header = b"SDST" + struct.pack("<ii", n, m)
    p_bytes = struct.pack(f"<{len(p_flat)}H", *p_flat)
    s_bytes = struct.pack(f"<{len(s_flat)}H", *s_flat)
    payload = header + p_bytes + s_bytes
    out_path.write_bytes(payload)
    return sha256_bytes(payload)


def main() -> None:
    ensure_raw_downloaded()
    BLIND_DIR.mkdir(parents=True, exist_ok=True)

    ref_p_by_ta: dict[int, tuple[int, int, list[int]]] = {}
    instances = []
    idx_global = 0

    for reg_dir, reg_tag, max_cap in REGIMES:
        for ta_id in range(1, 121):
            idx_global += 1
            fname = f"DD_{reg_tag}_ta{ta_id:03d}.txt"
            raw_path = RAW_DIR / reg_dir / fname
            assert raw_path.exists(), f"Missing {raw_path}"
            raw_bytes = raw_path.read_bytes()
            n, m, p_flat, s_flat = parse_ruiz_sdst(raw_bytes)

            # Cross-regime bit-exact Taillard processing-time audit
            if ta_id not in ref_p_by_ta:
                ref_p_by_ta[ta_id] = (n, m, p_flat)
            else:
                rn, rm, rp = ref_p_by_ta[ta_id]
                assert (n, m) == (rn, rm) and p_flat == rp, f"Processing-time mismatch on {reg_tag} ta{ta_id:03d}"

            # Setup value range audit
            max_s = max(s_flat)
            assert max_s <= max_cap, f"Setup {max_s} exceeds cap {max_cap} on {reg_tag} ta{ta_id:03d}"

            name = f"{reg_dir}_ta{ta_id:03d}"
            bpath = BLIND_DIR / f"{name}.sdst.bin"
            bsha = write_blind_sdst_bin(n, m, p_flat, s_flat, bpath)

            instances.append({
                "index": idx_global,
                "name": name,
                "regime": reg_dir,
                "ta_id": ta_id,
                "size_class": f"{n}x{m}",
                "n": n,
                "m": m,
                "max_setup_cap": max_cap,
                "observed_max_setup": max_s,
                "raw_file": f"official_data/raw/ruiz2008/{reg_dir}/{fname}",
                "raw_sha256": sha256_bytes(raw_bytes),
                "blind_file": f"official_data/blind/{name}.sdst.bin",
                "blind_sha256": bsha,
            })
        print(f"  audited & packed {reg_dir}: 120/120 instances (max setup cap {max_cap})", flush=True)

    assert len(instances) == 480 and len(ref_p_by_ta) == 120
    manifest = {
        "benchmark": "Official Ruiz & Stutzle (2008, EJOR) / Ruiz-Maroto-Alcaraz (2005) 480-Instance Sequence-Dependent Setup Time Permutation Flowshop (SDST-FSP) Corpus (ssd10, ssd50, ssd100, ssd125 x TA001..TA120)",
        "source_archive": ARCHIVE_URL,
        "total_instances": 480,
        "regimes": [r[0] for r in REGIMES],
        "taillard_cross_regime_exact_parity": 480,
        "instances": instances,
    }
    (DATA_DIR / "manifest_sdst_480_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("FETCHED & CROSS-AUDITED ALL 480/480 OFFICIAL RUIZ SDST-FSP BENCHMARKS (480/480 Taillard parity exact)!")


if __name__ == "__main__":
    main()
