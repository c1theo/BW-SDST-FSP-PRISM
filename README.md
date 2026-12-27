# BW-SDST-FSP-PRISM

Clean-room zero-dependency native C++20/OpenMP solver for the **Sequence-Dependent Setup Time Permutation Flowshop Scheduling Problem (`SDST-FSP`)**, evaluated and independently certified across **ALL 480/480 official Ruiz & Stutzle (2008, *EJOR*) / Ruiz-Maroto-Alcaraz (2005) benchmarks** (`ssd10`, `ssd50`, `ssd100`, `ssd125` x `TA001..TA120`, `20x5..500x20`).

## Headline Verified Results

- **Unanimous 3/3 Equal-Time 1T Ablation (`1,920` runs, `N = 480`, `seed = 42`):**
  - vs `NEH_Plain`: `478W-0T-2L`, `+4.438%` improvement, one-sided Wilcoxon `p = 1.218e-80`
  - vs `NEH_SDST_1LS`: `478W-1T-1L`, `+3.478%` improvement, one-sided Wilcoxon `p = 2.301e-80`
  - vs `IG_NoAccel_Abl`: `438W-18T-24L`, `+1.745%` improvement, one-sided Wilcoxon `p = 9.843e-75`
- **Deep 8T Verified Push (`264.34s` wall time, ALL `480/480` persisted `.sdst.sol` certificates independently verified):**
  - `-5.12%` mean (`-4.92%` median) makespan reduction vs `NEH_Plain` and `-2.44%` vs `IG_NoAccel_Abl` 1T (`464W-15T-1L`, `p = 3.547e-78`).
  - Monotonic scaling across all 4 official setup ratios: `SSD10 (-3.12%)`, `SSD50 (-4.72%)`, `SSD100 (-6.09%)`, `SSD125 (-6.56%)`.
  - `878,000` operations and `871,800` setup transitions verified by zero-shared-code `verify_sdst.py` at `0` overlaps and `0` drift (`15/15` hostile controls rejected; `5/5` pytest PASS).

## Quick Reproduction

```bash
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_sdst_fsp_prism.cpp -o bw_sdst_fsp_prism
./bw_sdst_fsp_prism --self-test
python fetch_sdst_ruiz480.py
python run_sdst_suite.py
python generate_sdst_report_and_plots.py
python -m pytest -v test_sdst_op16.py
```

## Artifacts

- Preprint PDF (`CC-BY-4.0`): `BW_SDST_FSP_PRISM_PREPRINT.pdf`
- Technical Report: `BW_SDST_FSP_PRISM_PAPER.md`
- 4-Panel Verification Dashboard: `results/sdst_prism_dashboard.png`
- Persisted Schedule Certificates (`480/480`): `results/certs/*.sdst.sol`

BespokeWorks AI Ltd (`https://bespokeworks.ai`) | Preprint `#241` (OR-Frontier Pillar `#37`)
