"""Turn saved TE matrices into results. No GPU, resumable, idempotent.

Reads every shard produced by run_benchmark.py and writes three tidy CSVs:

    records.csv      one row per (arm, system, method, seed, direction) with
                     every characterization in tende.metrics
    summary.csv      the same, averaged over seeds
    properties.csv   estimate-vs-analytic comparison for the matrix
                     properties (lag spectrum, diagnostics, asymmetry,
                     conditioning sensitivity)

and prints the headline tables. The notebook reads these CSVs — it does not
recompute anything.

    python experiments/analyze.py --bench results/bench
    python experiments/analyze.py --bench results/bench --quiet   # CSVs only
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tende_datasets import REGISTRY, reverse_ground_truth_matrix  # noqa: E402
from tende.metrics import (  # noqa: E402
    characterize,
    conditioning_sensitivity,
    diagnostics,
    directional_asymmetry,
    lag_spectrum,
)

ARM_OF = {"tende-amortized": "amortized", "tende-fixed": "fixed"}


def load(bench: Path) -> list[dict]:
    recs = []
    for f in sorted(bench.glob("*/matrices.json")):
        recs.extend(json.load(open(f)))
    return recs


def build_records(recs: list[dict]) -> list[dict]:
    """One row per record per direction, with all characterizations."""
    rows = []
    for r in recs:
        M_xy, M_yx, M_gt = (np.array(r[k], float) for k in ("M_xy", "M_yx", "M_gt"))
        base = dict(arm=ARM_OF.get(r["method"], "baselines"), system=r["system"],
                    method=r["method"], seed=r["seed"], runtime_s=r["runtime_s"],
                    true_lags=str(r["true_lags"]))
        row = dict(base, direction="causal")
        row.update(characterize(M_xy, M_yx, M_gt, r["true_lags"]))
        rows.append(row)

        rev = reverse_ground_truth_matrix(r["system"], *M_yx.shape)
        row_r = dict(base, direction="null")
        row_r.update(characterize(M_yx, M_xy, rev, [] if rev is not None else None))
        rows.append(row_r)
    return rows


def build_properties(recs: list[dict]) -> list[dict]:
    """Estimated vs analytic value for each matrix property."""
    rows = []
    for r in recs:
        M, Myx, G = (np.array(r[k], float) for k in ("M_xy", "M_yx", "M_gt"))
        est = dict(**{f"spectrum_{k}": v for k, v in lag_spectrum(M).items()},
                   **{f"diag_{k}": v for k, v in diagnostics(M).items()},
                   **{f"cond_{k}": v for k, v in conditioning_sensitivity(M).items()},
                   **{f"asym_{k}": v for k, v in directional_asymmetry(M, Myx).items()})
        gt = dict(**{f"spectrum_{k}": v for k, v in lag_spectrum(G).items()},
                  **{f"cond_{k}": v for k, v in conditioning_sensitivity(G).items()})
        for key, value in est.items():
            rows.append(dict(system=r["system"], method=r["method"], seed=r["seed"],
                             metric=key, value=value, truth=gt.get(key),
                             rmse=float(np.sqrt(((M - G) ** 2).mean()))))
    return rows


def write_csv(rows, path):
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {path}  ({len(rows)} rows)")


def summarize(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["arm"], r["system"], r["method"], r["direction"])].append(r)
    numeric = [k for k in rows[0] if isinstance(rows[0].get(k), (int, float))
               and not isinstance(rows[0].get(k), bool)]
    out = []
    for (arm, system, method, direction), rs in sorted(grouped.items()):
        s = dict(arm=arm, system=system, method=method, direction=direction,
                 n_seeds=len(rs))
        for k in numeric:
            v = [r[k] for r in rs if isinstance(r.get(k), (int, float))
                 and np.isfinite(r[k])]
            if v:
                s[k], s[k + "_std"] = float(np.mean(v)), float(np.std(v))
        s["lag_exact_rate"] = float(np.mean([bool(r.get("lag_exact_match")) for r in rs]))
        s["detected_example"] = str(rs[0].get("detected_lags"))
        out.append(s)
    return out


def report(summary):
    methods = sorted({s["method"] for s in summary})
    systems = [s for s in REGISTRY if any(x["system"] == s for x in summary)]

    def table(title, key, direction="causal", fmt="{:>15.4f}", truth_key=None):
        print(f"\n=== {title} ===")
        print(f"  {'system':22s}" + "".join(f"{m.replace('tende-','T-'):>15s}"
                                            for m in methods))
        for sysname in systems:
            cells = []
            for m in methods:
                hit = [x for x in summary if x["system"] == sysname
                       and x["method"] == m and x["direction"] == direction]
                v = hit[0].get(key) if hit else None
                cells.append(fmt.format(v) if isinstance(v, (int, float))
                             and np.isfinite(v) else f"{'-':>15s}")
            print(f"  {sysname:22s}" + "".join(cells))

    table("matrix RMSE vs analytic ground truth (causal direction)", "acc_rmse")
    table("lag recovery: exact-match rate over seeds", "lag_exact_rate", fmt="{:>15.2f}")
    table("null direction: RMSE (should be ~0)", "acc_rmse", direction="null")
    table("cost: seconds for the full matrix, both directions", "runtime_s",
          fmt="{:>15.0f}")

    print("\n=== amortization: accuracy and cost ===")
    for sysname in systems:
        a = [x for x in summary if x["system"] == sysname
             and x["method"] == "tende-amortized" and x["direction"] == "causal"]
        f = [x for x in summary if x["system"] == sysname
             and x["method"] == "tende-fixed" and x["direction"] == "causal"]
        if a and f:
            print(f"  {sysname:22s} RMSE {a[0]['acc_rmse']:.4f} vs {f[0]['acc_rmse']:.4f}"
                  f"   speedup {f[0]['runtime_s']/a[0]['runtime_s']:5.1f}x")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", type=Path, default=Path("results/bench"))
    p.add_argument("--out", type=Path, default=None, help="defaults to <bench>")
    p.add_argument("--quiet", action="store_true", help="write CSVs, skip tables")
    args = p.parse_args()
    out = args.out or args.bench
    out.mkdir(parents=True, exist_ok=True)

    recs = load(args.bench)
    if not recs:
        print(f"no shards under {args.bench} — run experiments/run_benchmark.py first")
        return
    print(f"loaded {len(recs)} matrices from {args.bench}")

    rows = build_records(recs)
    write_csv(rows, out / "records.csv")
    summary = summarize(rows)
    write_csv(summary, out / "summary.csv")
    write_csv(build_properties(recs), out / "properties.csv")
    if not args.quiet:
        report(summary)


if __name__ == "__main__":
    main()
