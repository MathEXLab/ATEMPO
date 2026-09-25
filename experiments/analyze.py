"""Turn saved TE matrices into results. No GPU, resumable, idempotent.

Reads every shard produced by run_benchmark.py and writes three tidy CSVs:

    records.csv      one row per (arm, system, method, seed, direction) with
                     every characterization in atempo.metrics
    summary.csv      the same, averaged over seeds
    properties.csv   estimate-vs-analytic comparison for the matrix
                     properties (lag spectrum, diagnostics, asymmetry,
                     conditioning sensitivity)

and prints the headline tables. The notebook reads these CSVs — it does not
recompute anything.

    python experiments/analyze.py --bench results/synthetic/bench
    python experiments/analyze.py --bench results/synthetic/bench --quiet   # CSVs only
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

from atempo_datasets import (  # noqa: E402
    REGISTRY,
    reverse_ground_truth_matrix,
    source_dim,
)
from atempo.baselines import (  # noqa: E402
    NOT_TE_ESTIMAND,
    RELATIVE_DETECTION_ONLY,
)
from atempo.metrics import (  # noqa: E402
    characterize,
    diagnostics,
    directional_asymmetry,
    lag_spectrum,
)
try:                                   # dropped from atempo.metrics; only properties.csv used it
    from atempo.metrics import conditioning_sensitivity  # noqa: E402
except ImportError:
    conditioning_sensitivity = None

ARM_OF = {"ATEMPO lag only": "amortized", "TENDE": "fixed"}

# The methods that cover the whole suite, so an intersection over them keeps
# the long-delay mean-blind systems. Excludes `agm` (NaN at K=30); TENDE is
# listed separately because its K=30 runs (90 fits per seed) came last.
WIDE_METHODS = ["ATEMPO lag only", "ATEMPO", "mine", "npeet",
                "njee", "ccmi", "pcmi"]


def load(bench: Path) -> list[dict]:
    """Every matrix under the bench, restricted to the systems in the registry:
    result folders may hold systems that were dropped from the paper."""
    from atempo_datasets import REGISTRY
    recs, skipped = [], set()
    for f in sorted(bench.glob("*/matrices.json")):
        for r in json.load(open(f)):
            if r["system"] in REGISTRY:
                recs.append(r)
            else:
                skipped.add(r["system"])
    if skipped:
        print(f"skipping systems not in the registry: {sorted(skipped)}")
    return recs


def build_records(recs: list[dict]) -> list[dict]:
    """One row per record per direction, with all characterizations."""
    rows = []
    for r in recs:
        M_xy, M_yx, M_gt = (np.array(r[k], float) for k in ("M_xy", "M_yx", "M_gt"))
        base = dict(arm=ARM_OF.get(r["method"], "baselines"), system=r["system"],
                    method=r["method"], seed=r["seed"], runtime_s=r["runtime_s"],
                    true_lags=str(r["true_lags"]))
        # `detect_lags`' absolute floor is in nats, so it is meaningless for a
        # method on another scale and silently reads a genuine small-magnitude
        # peak as "no lag". Relative rule only for those. This is the SCALE
        # set, so it covers pcmi as well as liang.
        det = dict(floor=0.0) if r["method"] in RELATIVE_DETECTION_ONLY else {}
        row = dict(base, direction="causal")
        row.update(characterize(M_xy, M_yx, M_gt, r["true_lags"], **det))
        rows.append(row)

        rev = reverse_ground_truth_matrix(r["system"], *M_yx.shape)
        row_r = dict(base, direction="null")
        row_r.update(characterize(M_yx, M_xy, rev,
                                  [] if rev is not None else None, **det))
        rows.append(row_r)
    return rows


def build_properties(recs: list[dict]) -> list[dict]:
    """Estimated vs analytic value for each matrix property."""
    rows = []
    for r in recs:
        M, Myx, G = (np.array(r[k], float) for k in ("M_xy", "M_yx", "M_gt"))
        est = dict(**{f"spectrum_{k}": v for k, v in lag_spectrum(M).items()},
                   **{f"diag_{k}": v for k, v in diagnostics(M).items()},
                   **({f"cond_{k}": v for k, v in conditioning_sensitivity(M).items()} if conditioning_sensitivity else {}),
                   **{f"asym_{k}": v for k, v in directional_asymmetry(M, Myx).items()})
        gt = dict(**{f"spectrum_{k}": v for k, v in lag_spectrum(G).items()},
                  **({f"cond_{k}": v for k, v in conditioning_sensitivity(G).items()} if conditioning_sensitivity else {}))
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
        # `lag_exact_rate` demands the detected SET equal the planted set, which
        # penalises any estimator whose profile is smeared across neighbouring
        # lags even when its peak is exactly right -- `liang` (a two-lag ridge,
        # no history depth to separate adjacent delays) and `pcmi` (ordinal
        # windows at lags within m of each other overlap) both are. The top-1
        # rate is the fair reading for those two; quote it alongside, not
        # instead, since a single clean lag is still the stronger result.
        s["lag_top1_rate"] = float(np.mean([bool(r.get("lag_top1_correct")) for r in rs]))
        # how often nothing at all was detected -- the "no lag" answer. For the
        # RELATIVE_DETECTION_ONLY methods this is 0 by construction
        # (floor=0.0 above), so their false-positive behaviour has to be read
        # off direction="null".
        s["no_detection_rate"] = float(np.mean(
            [str(r.get("detected_lags")) in ("[]", "") for r in rs]))
        s["detected_example"] = str(rs[0].get("detected_lags"))
        out.append(s)
    return out


def dim_split(summary, methods=None, direction="causal"):
    """Relative error at the true delay, split by SOURCE DIMENSION.

    Pooling a mixed-dimension suite into one mean reports the suite's
    composition rather than the estimators (SUMMARY 4.17), so the split is the
    table, not a refinement of it.

    Two things this is careful about:

    * **Equal weight per system, not per row.** Averaged within a system over
      seeds first, then across systems, so a system that happens to have more
      seeds does not dominate.
    * **Strict intersection of systems.** The arms in `results/synthetic/bench` were run
      at different times over different `--systems` selections, so the methods
      do NOT all cover the same systems -- `baselines2` ran the full registry
      while the older arms ran a subset. Comparing raw per-method means would
      silently compare different suites, so only systems that EVERY listed
      method has are used, and what got dropped is printed.
    """
    have = defaultdict(set)
    for s in summary:
        if s["direction"] == direction and np.isfinite(
                s.get("acc_relerr_true_lag", float("nan"))):
            have[s["method"]].add(s["system"])
    methods = methods or sorted(have)
    methods = [m for m in methods if m in have and m not in NOT_TE_ESTIMAND]
    if not methods:
        return
    common = set.intersection(*(have[m] for m in methods))

    print(f"\n=== relative error % at true delay, by source dimension "
          f"({direction}) ===")
    print(f"  {len(common)} systems common to all {len(methods)} methods")
    for m in methods:
        dropped = sorted(have[m] - common)
        if dropped:
            print(f"    {m:18s} also has, unused: {', '.join(dropped)}")

    buckets = defaultdict(list)
    for sysname in common:
        buckets[source_dim(sysname)].append(sysname)

    print(f"  {'source dim':<14}" + "".join(
        f"{m.replace('tende-', 'T-'):>17s}" for m in methods))
    for dim in sorted(buckets):
        cells = []
        for m in methods:
            vals = [x["acc_relerr_true_lag"] for x in summary
                    if x["method"] == m and x["direction"] == direction
                    and x["system"] in buckets[dim]
                    and np.isfinite(x.get("acc_relerr_true_lag", float("nan")))]
            cells.append(f"{np.mean(vals):>17.1f}" if vals else f"{'-':>17s}")
        label = f"{dim} ({len(buckets[dim])} sys)"
        print(f"  {label:<14}" + "".join(cells))


def report(summary):
    methods = sorted({s["method"] for s in summary})
    systems = [s for s in REGISTRY if any(x["system"] == s for x in summary)]
    # Only `liang` is dropped from the accuracy tables, and only because it is
    # a RATE (nats per unit time): its distance from the analytic TE is a units
    # mismatch, not an estimation error, even on systems where it recovers the
    # lag. `pcmi` stays -- symbol CMI is in nats and sits at or below the true
    # TE everywhere, so it reads as a lower bound. `liang` keeps every lag and
    # cost row. This must match notebooks/results.ipynb, which gates on the
    # same set via `m_avail_te`.
    te_methods = [m for m in methods if m not in NOT_TE_ESTIMAND]

    def table(title, key, direction="causal", fmt="{:>15.4f}", truth_key=None,
              methods=methods):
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

    table("matrix RMSE vs analytic ground truth (causal direction)", "acc_rmse",
          methods=te_methods)
    table("relative error % at the true delay, TE(k*, l=1)",
          "acc_relerr_true_lag", fmt="{:>15.1f}", methods=te_methods)
    table("lag recovery: exact-match rate over seeds", "lag_exact_rate", fmt="{:>15.2f}")
    table("lag recovery: TOP-1 rate (peak lag correct; fair to liang/pcmi)",
          "lag_top1_rate", fmt="{:>15.2f}")
    table("null direction: RMSE (should be ~0)", "acc_rmse", direction="null",
          methods=te_methods)
    table("cost: seconds for the full matrix, both directions", "runtime_s",
          fmt="{:>15.0f}")

    print("\n=== amortization: accuracy and cost ===")
    for sysname in systems:
        a = [x for x in summary if x["system"] == sysname
             and x["method"] == "ATEMPO lag only" and x["direction"] == "causal"]
        f = [x for x in summary if x["system"] == sysname
             and x["method"] == "TENDE" and x["direction"] == "causal"]
        if a and f:
            print(f"  {sysname:22s} RMSE {a[0]['acc_rmse']:.4f} vs {f[0]['acc_rmse']:.4f}"
                  f"   speedup {f[0]['runtime_s']/a[0]['runtime_s']:5.1f}x")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", type=Path, default=Path("results/synthetic/bench"))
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
        # Two intersections, because two methods cover less of the suite than
        # the rest and each would silently shrink the comparison:
        #   agm          returns NaN outright on the K=30 long-delay systems
        #   TENDE  covers them too, but at ~K*L times the cost (about 15 h per
        #                (system, seed) at K=30), so it is reported separately
        # The headline table therefore drops both, which keeps the mean-blind
        # systems (lag_sq_m20, lag_vol_m20) in the pool -- they are the ones
        # that discriminate, so losing them would flatter the linear methods.
        dim_split(summary, methods=WIDE_METHODS)
        dim_split(summary, methods=WIDE_METHODS + ["TENDE"])


if __name__ == "__main__":
    main()
