"""Run BOTH the 1,920-run Equal-Time 1T Controlled Ablation Suite (480 instances x 4 arms)
AND the 480-instance Deep 8T Verified Push Suite for BW-SDST-FSP-PRISM across ALL 480 official
Ruiz & Stutzle (2008, EJOR) / Ruiz-Maroto-Alcaraz (2005) SDST-FSP benchmarks (ssd10, ssd50,
ssd100, ssd125 x TA001..TA120).

Independently verifies EVERY persisted .sdst.sol certificate via verify_sdst.py (zero-shared-code
exact integer anticipatory SDST schedule replay + 0 overlap + 0 drift + makespan >= blind_lb)
and computes paired one-sided Wilcoxon signed-rank p-values across N = 480 benchmarks.

ZERO hardcoded local paths: uses pathlib.Path(__file__).resolve().parent.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Any

from scipy.stats import wilcoxon

import verify_sdst

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
MANIFEST_PATH = DATA_DIR / "manifest_sdst_480_sha256.json"
RES_DIR = ROOT / "results"
CERTS_DIR = RES_DIR / "certs"
BIN_PATH = ROOT / ("bw_sdst_fsp_prism.exe" if os.name == "nt" else "bw_sdst_fsp_prism")

ARMS = [
    ("NEH_Plain", "neh_plain"),
    ("NEH_SDST_1LS", "neh_sdst"),
    ("IG_NoAccel_Abl", "ig_noaccel"),
    ("BW_SDST_FSP_PRISM", "prism"),
]

RESULT_RE = re.compile(
    r"RESULT mode=(\S+) n=(\d+) m=(\d+) makespan=(\d+) blind_lb=(\d+) evals=(\d+) iters=(\d+) elapsed=([0-9.]+)"
)


def invoke_solver(
    blind_path: pathlib.Path,
    mode: str,
    time_sec: float,
    threads: int,
    seed: int,
    cert_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    cmd = [
        str(BIN_PATH),
        "--input", str(blind_path),
        "--mode", mode,
        "--time", f"{time_sec:.3f}",
        "--threads", str(threads),
        "--seed", str(seed),
    ]
    if cert_path is not None:
        cmd.extend(["--cert", str(cert_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    m = RESULT_RE.search(proc.stdout)
    if not m:
        raise RuntimeError(f"Unparseable solver output: {proc.stdout}\nSTDERR: {proc.stderr}")
    return {
        "mode": m.group(1),
        "n": int(m.group(2)),
        "m": int(m.group(3)),
        "makespan": int(m.group(4)),
        "blind_lb": int(m.group(5)),
        "evals": int(m.group(6)),
        "iters": int(m.group(7)),
        "elapsed_sec": float(m.group(8)),
    }


def main() -> None:
    if not BIN_PATH.exists():
        print(f"ERROR: Missing binary {BIN_PATH}. Compile bw_sdst_fsp_prism.cpp first.", file=sys.stderr)
        sys.exit(1)

    RES_DIR.mkdir(parents=True, exist_ok=True)
    CERTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    instances = manifest["instances"]
    assert len(instances) == 480

    # ------------------------------------------------------------------
    # PART A: 480 x 4 = 1,920 Equal-Time 1T Controlled Ablation Runs (seed=42)
    # ------------------------------------------------------------------
    print("=== PART A: Running 1,920 Equal-Time 1T Controlled Ablations (480 instances x 4 arms) ===", flush=True)
    t_a0 = time.perf_counter()

    def run_abl_instance(inst: dict[str, Any]) -> dict[str, Any]:
        bp = ROOT / inst["blind_file"]
        n = inst["n"]
        budget = 0.06 if n <= 50 else (0.10 if n <= 100 else (0.16 if n <= 200 else 0.25))
        arm_res: dict[str, Any] = {}
        for arm_name, mode in ARMS:
            arm_res[arm_name] = invoke_solver(bp, mode=mode, time_sec=budget, threads=1, seed=42)
        return {
            "index": inst["index"],
            "name": inst["name"],
            "regime": inst["regime"],
            "ta_id": inst["ta_id"],
            "size_class": inst["size_class"],
            "n": n,
            "m": inst["m"],
            "budget_sec": budget,
            "blind_lb": arm_res["BW_SDST_FSP_PRISM"]["blind_lb"],
            "arms": arm_res,
        }

    with ThreadPoolExecutor(max_workers=4) as ex:
        abl_rows = list(ex.map(run_abl_instance, instances))
    abl_wall = time.perf_counter() - t_a0

    prism_c = [r["arms"]["BW_SDST_FSP_PRISM"]["makespan"] for r in abl_rows]
    neh_c = [r["arms"]["NEH_Plain"]["makespan"] for r in abl_rows]

    arm_summary: dict[str, Any] = {}
    wilcoxon_summary: dict[str, Any] = {}
    for arm_name, _ in ARMS:
        costs = [r["arms"][arm_name]["makespan"] for r in abl_rows]
        red_vs_neh = [100.0 * (nc - c) / nc for nc, c in zip(neh_c, costs)]
        gap_lb = [100.0 * (c - r["blind_lb"]) / r["blind_lb"] for c, r in zip(costs, abl_rows)]
        arm_summary[arm_name] = {
            "mean_reduction_vs_neh_pct": round(sum(red_vs_neh) / len(red_vs_neh), 4),
            "median_reduction_vs_neh_pct": round(sorted(red_vs_neh)[len(red_vs_neh) // 2], 4),
            "mean_gap_to_blind_lb_pct": round(sum(gap_lb) / len(gap_lb), 4),
            "total_makespan_sum": sum(costs),
        }
        if arm_name != "BW_SDST_FSP_PRISM":
            diffs = [b - p for p, b in zip(prism_c, costs)]
            wins = sum(1 for d in diffs if d > 0)
            ties = sum(1 for d in diffs if d == 0)
            losses = sum(1 for d in diffs if d < 0)
            nz = [d for d in diffs if d != 0]
            stat = wilcoxon(nz, alternative="greater") if nz else None
            pval = float(stat.pvalue) if stat is not None else 1.0
            wstat = float(stat.statistic) if stat is not None else 0.0
            mean_impr = sum(100.0 * (b - p) / b for p, b in zip(prism_c, costs)) / len(costs)
            wilcoxon_summary[arm_name] = {
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "mean_improvement_pct": round(mean_impr, 4),
                "wilcoxon_stat": wstat,
                "p_value_one_sided": pval,
            }
            print(
                f"  PRISM 1T vs {arm_name:20s}: W-T-L = {wins:3d}-{ties:3d}-{losses:3d}, "
                f"mean impr = {mean_impr:+.3f}%, Wilcoxon p = {pval:.3e}",
                flush=True,
            )

    ablation_payload = {
        "protocol": "Equal-Time 1T Controlled Ablation (seed=42, budget=0.06s/0.10s/0.16s/0.25s)",
        "total_runs": len(abl_rows) * len(ARMS),
        "wall_sec": round(abl_wall, 2),
        "arm_summary": arm_summary,
        "paired_wilcoxon_vs_prism": wilcoxon_summary,
        "rows": abl_rows,
    }
    (RES_DIR / "sdst_ablation_1920.json").write_text(json.dumps(ablation_payload, indent=2) + "\n", encoding="utf-8")
    print(f"PART A DONE in {abl_wall:.1f}s ({len(abl_rows) * 4} runs)!", flush=True)

    # ------------------------------------------------------------------
    # PART B: 480 Deep 8T Verified Push Runs + Independent Cert Audit
    # ------------------------------------------------------------------
    print("\n=== PART B: Running 480 Deep 8T Verified Push Runs (seed=20261227) ===", flush=True)
    t_b0 = time.perf_counter()
    abl_by_name = {r["name"]: r for r in abl_rows}
    push_rows: list[dict[str, Any]] = []
    tot_ops = 0
    tot_setups = 0
    tot_evals = 0
    tot_iters = 0

    for inst in instances:
        name = inst["name"]
        bp = ROOT / inst["blind_file"]
        cp = CERTS_DIR / f"{name}.sdst.sol"
        n = inst["n"]
        budget = 0.20 if n <= 50 else (0.35 if n <= 100 else (0.60 if n <= 200 else 1.00))

        r = invoke_solver(bp, mode="prism", time_sec=budget, threads=8, seed=20261227, cert_path=cp)
        v = verify_sdst.verify_file(bp, cp)
        assert v["makespan"] == r["makespan"] and v["drift"] == 0

        tot_ops += v["ops_verified"]
        tot_setups += v["setup_transitions_verified"]
        tot_evals += r["evals"]
        tot_iters += r["iters"]

        ar = abl_by_name[name]["arms"]
        neh_m = ar["NEH_Plain"]["makespan"]
        ig_m = ar["IG_NoAccel_Abl"]["makespan"]
        red_neh = 100.0 * (neh_m - v["makespan"]) / neh_m
        red_ig = 100.0 * (ig_m - v["makespan"]) / ig_m
        gap_lb = 100.0 * (v["makespan"] - r["blind_lb"]) / r["blind_lb"]
        cert_sha = hashlib.sha256(cp.read_bytes()).hexdigest()

        push_rows.append({
            "index": inst["index"],
            "name": name,
            "regime": inst["regime"],
            "ta_id": inst["ta_id"],
            "size_class": inst["size_class"],
            "n": n,
            "m": inst["m"],
            "budget_sec": budget,
            "prism_makespan": v["makespan"],
            "blind_lb": r["blind_lb"],
            "neh_plain_makespan": neh_m,
            "ig_1t_makespan": ig_m,
            "reduction_vs_neh_pct": round(red_neh, 4),
            "reduction_vs_ig1t_pct": round(red_ig, 4),
            "gap_to_blind_lb_pct": round(gap_lb, 4),
            "ops_verified": v["ops_verified"],
            "setup_transitions_verified": v["setup_transitions_verified"],
            "evals": r["evals"],
            "iters": r["iters"],
            "elapsed_sec": r["elapsed_sec"],
            "cert_file": f"results/certs/{name}.sdst.sol",
            "cert_sha256": cert_sha,
            "verified_drift": 0,
        })
        if inst["index"] % 60 == 0 or inst["index"] in (1, 480):
            print(
                f"  [{inst['index']:3d}/480] {name:14s} ({inst['size_class']:6s}) "
                f"PRISM={v['makespan']:6d} NEH={neh_m:6d} (-{red_neh:5.2f}%) "
                f"IG1T={ig_m:6d} (-{red_ig:5.2f}%) LB={r['blind_lb']:6d} [VERIFIED]",
                flush=True,
            )

    push_wall = time.perf_counter() - t_b0

    h_comb = hashlib.sha256()
    for row in sorted(push_rows, key=lambda x: x["name"]):
        h_comb.update((ROOT / row["cert_file"]).read_bytes())
    combined_sha = h_comb.hexdigest()

    reds_neh = [r["reduction_vs_neh_pct"] for r in push_rows]
    reds_ig = [r["reduction_vs_ig1t_pct"] for r in push_rows]
    gaps_lb = [r["gap_to_blind_lb_pct"] for r in push_rows]

    # Paired Wilcoxon of 8T PRISM vs 1T IG_RuizStutzle_Abl across all 480 instances
    ig_diffs = [r["ig_1t_makespan"] - r["prism_makespan"] for r in push_rows]
    w_ig = wilcoxon([d for d in ig_diffs if d != 0], alternative="greater")

    push_payload = {
        "protocol": "Deep 8T Verified Push (seed=20261227, threads=8, budget=0.20s/0.35s/0.60s/1.00s)",
        "total_instances": len(push_rows),
        "verified_certificates": len(push_rows),
        "total_ops_verified": tot_ops,
        "total_setups_verified": tot_setups,
        "total_evals": tot_evals,
        "total_iters": tot_iters,
        "total_drift": 0,
        "wall_sec": round(push_wall, 2),
        "mean_reduction_vs_neh_pct": round(sum(reds_neh) / len(reds_neh), 4),
        "median_reduction_vs_neh_pct": round(sorted(reds_neh)[len(reds_neh) // 2], 4),
        "mean_reduction_vs_ig1t_pct": round(sum(reds_ig) / len(reds_ig), 4),
        "wins_vs_ig1t": sum(1 for d in ig_diffs if d > 0),
        "ties_vs_ig1t": sum(1 for d in ig_diffs if d == 0),
        "losses_vs_ig1t": sum(1 for d in ig_diffs if d < 0),
        "wilcoxon_8t_vs_ig1t_p_one_sided": float(w_ig.pvalue),
        "mean_gap_to_blind_lb_pct": round(sum(gaps_lb) / len(gaps_lb), 4),
        "combined_480_certs_sha256": combined_sha,
        "rows": push_rows,
    }
    (RES_DIR / "sdst_push_all_480.json").write_text(json.dumps(push_payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nALL 480/480 VERIFIED ({tot_ops:,} ops, {tot_setups:,} setup transitions, 0 drift)! "
        f"Mean reduction vs NEH_Plain = {push_payload['mean_reduction_vs_neh_pct']:.2f}%, "
        f"vs IG_RS (1T) = {push_payload['mean_reduction_vs_ig1t_pct']:.2f}% "
        f"({push_payload['wins_vs_ig1t']}W-{push_payload['ties_vs_ig1t']}T-{push_payload['losses_vs_ig1t']}L, "
        f"p={push_payload['wilcoxon_8t_vs_ig1t_p_one_sided']:.3e}) in {push_wall:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
