"""One-time migration of pre-restructure benchmark results.

The old layout stored shards as

    results/lag_bench/shard_<system>_seed<N>/lag_bench_seed<N>.json
    results/lag_bench_fixed/shard_<system>_seed<N>/lag_bench_seed<N>.json

which cannot simply be renamed, because a single old file mixes methods from
two different arms (lag_bench holds tende-amortized AND var/npeet/agm) while
the new layout keys shards on (arm, system, seed):

    results/bench/<arm>__<system>__seed<N>/matrices.json

So each old file is split by arm. The analytic ground truth is also
regenerated from tende_datasets, which permanently applies the flat_linear
correction (its TE is not flat in l — deeper target conditioning explains away
~0.002 nats), fixing records saved before that was known.

Copies, never deletes — the old directories are left untouched.

    python experiments/migrate_legacy_results.py --out results/bench
    python experiments/migrate_legacy_results.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tende_datasets import REGISTRY, ground_truth_matrix  # noqa: E402

ARM_OF = {"tende-amortized": "amortized", "tende-fixed": "fixed",
          "var": "baselines", "npeet": "baselines", "agm": "baselines"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", type=Path,
                   default=[Path("results/lag_bench"), Path("results/lag_bench_fixed")])
    p.add_argument("--out", type=Path, default=Path("results/bench"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    records = []
    for src in args.sources:
        found = sorted(src.glob("shard_*/lag_bench_seed*.json"))
        if not found:
            print(f"  [warn] nothing under {src}")
        for f in found:
            records.extend(json.load(open(f)))
    if not records:
        print("no legacy records found")
        return
    print(f"loaded {len(records)} legacy records from {len(args.sources)} directories")

    grouped = defaultdict(list)
    unknown = set()
    for r in records:
        arm = ARM_OF.get(r["method"])
        if arm is None:
            unknown.add(r["method"])
            continue
        if r["system"] not in REGISTRY:
            unknown.add(r["system"])
            continue
        grouped[(arm, r["system"], int(r["seed"]))].append(r)
    if unknown:
        print(f"  [warn] skipped unrecognised methods/systems: {sorted(unknown)}")

    n_fixed_gt = 0
    for (arm, system, seed), recs in sorted(grouped.items()):
        d = args.out / f"{arm}__{system}__seed{seed}"
        out_recs = []
        for r in recs:
            M_xy = np.array(r["M_xy"], float)
            K, L = M_xy.shape
            gt_new = ground_truth_matrix(system, K, L)
            if not np.allclose(gt_new, np.array(r["M_gt"], float), atol=1e-12):
                n_fixed_gt += 1
            out_recs.append(dict(
                system=system, method=r["method"], seed=seed,
                max_k=K, max_l=L, samples=r.get("samples", 10_000),
                epochs=r.get("epochs", 500), runtime_s=r.get("runtime_s"),
                true_lags=list(REGISTRY[system].true_lags),
                M_xy=r["M_xy"], M_yx=r["M_yx"], M_gt=gt_new.tolist()))
        if args.dry_run:
            print(f"  would write {d}/matrices.json  "
                  f"({len(out_recs)} records: {[x['method'] for x in out_recs]})")
            continue
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "matrices.json", "w") as f:
            json.dump(out_recs, f, indent=2)

    verb = "would create" if args.dry_run else "wrote"
    print(f"\n{verb} {len(grouped)} shards under {args.out}")
    print(f"  ground truth regenerated; {n_fixed_gt} records had a stale M_gt corrected")
    if not args.dry_run:
        print(f"\nnow run:  .venv/bin/python experiments/analyze.py --bench {args.out}")


if __name__ == "__main__":
    main()
