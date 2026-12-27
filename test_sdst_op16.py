"""OP-16 Zero-Trust Verification Suite for BW-SDST-FSP-PRISM (5 Independent Gates):
  1. Manifest SHA-256 integrity across all 480 instances, strict blind binary format, and
     bit-exact cross-regime Taillard processing-time parity.
  2. Live clean-room C++20/OpenMP compile (-Wall -Wextra -Werror) and exhaustive 8!=40,320 +
     10,000 Taillard O(nm) acceleration --self-test (max_drift=0).
  3. 15/15 hostile negative-control rejections on verify_sdst.py.
  4. Independent 480/480 certificate replay (0 overlaps, 0 drift) + 1,920-run Wilcoxon recomputation.
  5. Clean-room hygiene scan across all project text files (0 em/en dashes, 0 at-symbols, 0 local paths).

ZERO hardcoded local paths: uses pathlib.Path(__file__).resolve().parent.
STRICTLY GENERIC regex patterns ONLY.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib
import re
import subprocess
import tempfile

import pytest
from scipy.stats import wilcoxon

import fetch_sdst_ruiz480
import verify_sdst

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
RES_DIR = ROOT / "results"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_1_manifest_blindness_and_taillard_parity() -> None:
    manifest = json.loads((DATA_DIR / "manifest_sdst_480_sha256.json").read_text(encoding="utf-8"))
    assert manifest["total_instances"] == 480
    assert manifest["taillard_cross_regime_exact_parity"] == 480
    assert len(manifest["instances"]) == 480

    # Verify ALL 480 blind binary files exist and match pinned SHA-256 + strict SDST header
    by_ta: dict[int, list[int]] = {}
    for inst in manifest["instances"]:
        bp = ROOT / inst["blind_file"]
        assert bp.exists()
        assert sha256_file(bp) == inst["blind_sha256"]
        raw = bp.read_bytes()
        assert raw[:4] == b"SDST"
        expected_len = 12 + 2 * (inst["n"] * inst["m"] + inst["m"] * inst["n"] * inst["n"])
        assert len(raw) == expected_len

        # Spot-audit raw SHA-256 and cross-regime Taillard processing-time parity across representative ta_ids
        if inst["ta_id"] in (1, 31, 61, 91, 111):
            rp = ROOT / inst["raw_file"]
            assert rp.exists() and sha256_file(rp) == inst["raw_sha256"]
            n, m, p_flat, s_flat = fetch_sdst_ruiz480.parse_ruiz_sdst(rp.read_bytes())
            assert n == inst["n"] and m == inst["m"]
            assert max(s_flat) == inst["observed_max_setup"] <= inst["max_setup_cap"]
            if inst["ta_id"] not in by_ta:
                by_ta[inst["ta_id"]] = p_flat
            else:
                assert by_ta[inst["ta_id"]] == p_flat


def test_2_live_compile_and_self_test() -> None:
    src = ROOT / "bw_sdst_fsp_prism.cpp"
    assert src.exists()
    with tempfile.TemporaryDirectory() as td:
        exe = pathlib.Path(td) / ("bw_sdst_test.exe" if os.name == "nt" else "bw_sdst_test")
        cmd = [
            "g++", "-O3", "-march=native", "-fopenmp", "-std=c++20",
            "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe),
        ]
        cproc = subprocess.run(cmd, capture_output=True, text=True)
        assert cproc.returncode == 0, f"Compile failed:\n{cproc.stderr}"
        tproc = subprocess.run([str(exe), "--self-test"], capture_output=True, text=True)
        assert tproc.returncode == 0, f"Self-test failed:\n{tproc.stderr}"
        assert "SELF_TEST PASS: exhaustive_8fact=40320" in tproc.stdout
        assert "taillard_checks=10000 max_drift=0" in tproc.stdout


def test_3_hostile_verifier_negative_controls() -> None:
    bp = ROOT / "official_data/blind/ssd50_ta001.sdst.bin"
    cp = RES_DIR / "certs/ssd50_ta001.sdst.sol"
    base = json.loads(cp.read_text(encoding="utf-8"))
    ok = verify_sdst.verify_certificate(bp, base)
    assert ok["drift"] == 0 and ok["makespan"] == base["makespan"]

    def mutate(fn):
        d = copy.deepcopy(base)
        fn(d)
        return d

    hostile_cases = [
        mutate(lambda d: d.pop("makespan")),
        mutate(lambda d: d.pop("perm")),
        mutate(lambda d: d.__setitem__("makespan", True)),
        mutate(lambda d: d.__setitem__("makespan", 0)),
        mutate(lambda d: d.__setitem__("makespan", float(d["makespan"]))),
        mutate(lambda d: d["perm"].pop()),
        mutate(lambda d: d["perm"].__setitem__(0, False)),
        mutate(lambda d: d["perm"].__setitem__(0, -1)),
        mutate(lambda d: d["perm"].__setitem__(0, d["n"])),
        mutate(lambda d: d["perm"].__setitem__(1, d["perm"][0])),
        mutate(lambda d: d.__setitem__("makespan", d["makespan"] + 1)),
        mutate(lambda d: d.__setitem__("makespan", d["makespan"] - 1)),
        mutate(lambda d: d.__setitem__("n", d["n"] + 1)),
        mutate(lambda d: d.__setitem__("m", d["m"] + 1)),
        mutate(lambda d: d.__setitem__("blind_lb", d["makespan"] + 1)),
    ]
    assert len(hostile_cases) == 15
    for bad in hostile_cases:
        with pytest.raises(ValueError):
            verify_sdst.verify_certificate(bp, bad)


def test_4_independent_480_cert_replay_and_wilcoxon() -> None:
    push = json.loads((RES_DIR / "sdst_push_all_480.json").read_text(encoding="utf-8"))
    abl = json.loads((RES_DIR / "sdst_ablation_1920.json").read_text(encoding="utf-8"))
    assert push["total_instances"] == 480 and push["verified_certificates"] == 480

    h_comb = hashlib.sha256()
    tot_ops = 0
    tot_setups = 0
    for row in sorted(push["rows"], key=lambda x: x["name"]):
        bp = ROOT / f"official_data/blind/{row['name']}.sdst.bin"
        cp = ROOT / row["cert_file"]
        assert cp.exists()
        assert sha256_file(cp) == row["cert_sha256"]
        h_comb.update(cp.read_bytes())
        v = verify_sdst.verify_file(bp, cp)
        assert v["drift"] == 0
        assert v["makespan"] == row["prism_makespan"]
        assert v["makespan"] >= row["blind_lb"]
        tot_ops += v["ops_verified"]
        tot_setups += v["setup_transitions_verified"]

    assert h_comb.hexdigest() == push["combined_480_certs_sha256"]
    assert tot_ops == push["total_ops_verified"]
    assert tot_setups == push["total_setups_verified"]

    # Independently recompute all 3 paired one-sided Wilcoxon p-values from 1,920-run ablation
    assert abl["total_runs"] == 1920 and len(abl["rows"]) == 480
    prism_c = [r["arms"]["BW_SDST_FSP_PRISM"]["makespan"] for r in abl["rows"]]
    for arm in ["NEH_Plain", "NEH_SDST_1LS", "IG_NoAccel_Abl"]:
        base_c = [r["arms"][arm]["makespan"] for r in abl["rows"]]
        diffs = [b - p for p, b in zip(prism_c, base_c)]
        nz = [d for d in diffs if d != 0]
        stat = wilcoxon(nz, alternative="greater")
        rec = abl["paired_wilcoxon_vs_prism"][arm]
        assert rec["wins"] == sum(1 for d in diffs if d > 0)
        assert rec["ties"] == sum(1 for d in diffs if d == 0)
        assert rec["losses"] == sum(1 for d in diffs if d < 0)
        assert abs(float(stat.pvalue) - rec["p_value_one_sided"]) < 1e-12
        assert rec["p_value_one_sided"] < 0.01


def test_5_cleanroom_hygiene_and_generic_regex() -> None:
    path_pat = re.compile(r"([A-Za-z]:\\Users\\[A-Za-z0-9_-]+|/Users/[A-Za-z0-9_-]+/|/home/[A-Za-z0-9_-]+/)")
    checked = 0
    for ext in ("*.py", "*.cpp", "*.md", "*.json"):
        for fp in ROOT.rglob(ext):
            if "raw" in fp.parts or ".pytest_cache" in fp.parts or "__pycache__" in fp.parts:
                continue
            txt = fp.read_text(encoding="utf-8")
            assert "\u2014" not in txt, f"Em dash found in {fp}"
            assert "\u2013" not in txt, f"En dash found in {fp}"
            assert chr(64) not in txt, f"At-symbol found in {fp}"
            assert not path_pat.search(txt), f"Hardcoded local path found in {fp}"
            checked += 1
    assert checked >= 10
