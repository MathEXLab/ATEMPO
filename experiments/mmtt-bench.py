"""Can TENDE find a planted text -> time-series lag in MMTT-Bench?

MMTT-Bench pairs a synthetic signal with natural-language descriptions of what
the signal is about to do. Natively the text at step t describes step t+1, i.e.
a causal lag of 1. Re-aligning the two streams plants an arbitrary lag, and the
benchmark ships three text variants per timestep, which give a graded set of
conditions for free:

    correct      describes the true upcoming direction and magnitude
    incorrect    same domain and vocabulary, WRONG direction/magnitude
    irrelevant   generic statements carrying no information about the future
    shuffled     the `correct` text randomly permuted in time (our own null)

Expected ordering: `correct` recovers the planted lag with the largest gain;
`incorrect` is weaker but need not be zero (it is drawn from the same template
family, so it leaks the vocabulary and some structure); `irrelevant` and
`shuffled` should recover nothing.

This is a pseudo-real test: the signal and the text are synthetic, but the text
is real natural language and has to be embedded before any estimator can touch
it, so the pipeline is the one a real application would use.

Two properties of this data are worth stating plainly, because both bound what
the result can claim:

* **the target is quantised** to four levels, and §5.3 records that discrete
  data breaks this estimator class. `--dither` adds a small Gaussian jitter to
  restore a continuous density; the level is reported and swept by
  `--dither-sweep` so its influence is visible rather than assumed.
* **the series is short** (2048 steps with all three splits concatenated),
  just above the N ~ 1500 floor established in SUMMARY §4.8.

The two stages use DIFFERENT embedding dimensions on purpose, because they have
different sample budgets and the optima point opposite ways:

    detection (--dim 4)          recovery 1.00 at dim 4, 0.75 at 8, 0.33 at 16.
                                 K=8 lags x dim gives 8*dim source features, and
                                 the in-sample floor of SS4.5 grows faster than
                                 the signal: TE(correct)/TE(null) falls 3.6x ->
                                 2.5x -> 2.0x.
    forecasting (--forecast-dim  improvement at the oracle lag rises 22% (dim 4)
    16)                          -> 32% (8) -> 42% (16) -> 46% (32), with the
                                 shuffled null flat at ~0 throughout. A ridge on
                                 8*16 = 128 features against ~1400 training rows
                                 is comfortable; a density estimator on the same
                                 features is not.

Nothing forces the two to share a representation -- the detected lag is a
scalar. The leading principal components carry template phrasing, not content:
PC6 correlates 0.48 with the described direction and PC9 correlates 0.37 with
magnitude, while the best within the first four PCs is 0.26 and 0.10.

    python experiments/mmtt-bench.py --out results/mmtt/main
    python experiments/mmtt-bench.py --conditions correct --lags 1 2 3 --out results/mmtt/main
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BENCH = Path(__file__).resolve().parent.parent / "MMTT-Bench" / "datasets" / "benchmark_splits"
CONDITIONS = ["correct", "incorrect", "irrelevant", "shuffled"]


def load_series(splits=("train", "val", "test")):
    """Concatenate the splits into one continuous series.

    Returns (y, texts) where y[i] is the signal at step i and texts[cat][i] is
    that category's sentence for the same step. The splits are contiguous in t,
    so concatenating in t-order gives one unbroken series.
    """
    by_t = collections.defaultdict(dict)
    y_at = {}
    for sp in splits:
        d = json.loads((BENCH / f"{sp}.json").read_text())
        for p in d["points"]:
            by_t[p["t"]][p["category"]] = p["samples"][0]["text"]
            y_at[p["t"]] = p["y"]
    ts = sorted(by_t)
    cats = sorted({c for v in by_t.values() for c in v})
    y = np.array([y_at[t] for t in ts], dtype=float)
    texts = {c: [by_t[t].get(c, "") for t in ts] for c in cats}
    return y, texts, np.array(ts)


# MMTT-Bench's own default encoder, used by all five of its configs
DEFAULT_ENCODER = "sentence-transformers/all-distilroberta-v1"
_MODEL_CACHE: dict = {}


def encode(sentences, encoder=DEFAULT_ENCODER):
    """Sentences -> a (n, 768) embedding matrix, using MMTT-Bench's encoder.

    Cached per model name: the same sentences are re-used across every lag and
    seed, so the transformer runs once per condition rather than once per fit.
    `tfidf` is kept as a dependency-free fallback for machines without the
    model, and makes the result's dependence on the encoder checkable.
    """
    if encoder == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                               sublinear_tf=True).fit_transform(sentences).toarray()
    if encoder not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer
        _MODEL_CACHE[encoder] = SentenceTransformer(encoder)
    return np.asarray(_MODEL_CACHE[encoder].encode(
        list(sentences), batch_size=128, show_progress_bar=False))


def reduce_dim(Z, dim, seed=0):
    """768 dims is far more than a TE estimator can use on 2048 samples, so
    project onto the leading `dim` principal components and standardise.

    PCA is invariant to row order, so the shuffled condition reduces to a
    permutation of the same series: its marginal distribution is identical to
    `correct` and ONLY the time alignment differs. That is what makes it a
    clean null rather than a different dataset.
    """
    from sklearn.decomposition import PCA

    d = min(dim, Z.shape[1], Z.shape[0] - 1)
    R = PCA(n_components=d, random_state=seed).fit_transform(Z)
    return (R - R.mean(0)) / (R.std(0) + 1e-9)


def align(emb, y, lag):
    """Re-align so the causal lag becomes `lag`.

    Natively text[t] describes y[t+1], so y[t] is informed by text[t-1]: a lag
    of 1. Advancing the text by (lag-1) puts that same information at index
    t-lag, which is a planted delay of exactly `lag`.
    """
    shift = lag - 1
    if shift == 0:
        return emb, y
    return emb[shift:], y[:len(y) - shift]


def detect(args) -> None:
    """Stage 1 (GPU): plant each lag, run TENDE, record the detected lag."""
    from atempo import transfer_entropy_profile
    from atempo.metrics import marginal_gains

    y, texts, ts = load_series()
    print(f"series: {len(y)} steps, {len(np.unique(y))} distinct values "
          f"{np.unique(y)}; conditions available: {sorted(texts)}")
    print(f"planting lags {args.lags} on {args.conditions}, {args.seeds} seeds, "
          f"encoder={args.encoder}, dim={args.dim}, dither={args.dither}\n")

    csv_path = args.out / f"mmtt{args.tag}.csv"
    rows, t0 = [], time.time()
    for cond in args.conditions:
        base = texts["correct"] if cond == "shuffled" else texts[cond]
        emb_full = encode(base, args.encoder)
        print(f"  [{cond}] encoded {emb_full.shape[0]} sentences "
              f"-> {emb_full.shape[1]} dims, reducing to {args.dim}", flush=True)
        for lag in args.lags:
            for seed in range(args.seeds):
                rng = np.random.default_rng(seed)
                E = reduce_dim(emb_full, args.dim, seed=seed)
                src, tgt = align(E, y, lag)
                tgt = tgt + rng.normal(0.0, args.dither, len(tgt))
                if args.reverse:
                    # signal -> text: the SAME two series, roles swapped, so
                    # the comparison isolates direction and nothing else
                    src, tgt = tgt, src
                if cond == "shuffled":
                    # Permute the SOURCE, never the target. TE is
                    #   h(tgt | tgt_past) - h(tgt | tgt_past, src_past),
                    # so a null must destroy only the src<->tgt relationship
                    # and leave the target's own conditioning structure intact
                    # -- the in-sample floor of SS4.5 depends on how hard
                    # h(tgt | tgt_past) is to fit. Shuffling the target instead
                    # would make it white and measure a different estimation
                    # problem, so the two directions' nulls would not be
                    # comparable. (This was wrong for --reverse until fixed.)
                    src = src[rng.permutation(len(src))]
                M = transfer_entropy_profile(src, tgt, max_k=args.max_k,
                                             max_l=args.max_l,
                                             epochs=args.epochs, seed=seed)
                dte = marginal_gains(M).mean(axis=1)
                k_hat = int(np.argmax(dte)) + 1
                peak = float(dte[k_hat - 1])
                runner = float(np.sort(dte)[-2])
                rows.append(dict(
                    condition=cond, planted_lag=lag, seed=seed,
                    direction="signal->text" if args.reverse else "text->signal",
                    k_hat=k_hat, correct=bool(k_hat == lag),
                    te_max=float(M.max()), dte_peak=peak,
                    margin=peak / max(runner, 1e-9),
                    dte=";".join(f"{v:.5f}" for v in dte),
                    n=len(tgt), dim=args.dim, dither=args.dither,
                    encoder=args.encoder))
                print(f"  {cond:11s} lag={lag} seed{seed}: k_hat={k_hat} "
                      f"{'OK ' if k_hat == lag else 'MISS'} "
                      f"TE={M.max():.4f} dTE_peak={peak:.4f} "
                      f"margin={rows[-1]['margin']:.1f}x", flush=True)
                with open(csv_path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader(); w.writerows(rows)

    print(f"\ntotal {(time.time()-t0)/60:.0f}m — wrote {csv_path}")
    if not args.tag:
        summarize(rows, args)


def summarize(rows, args):
    print("\n=== lag recovery rate by condition ===")
    print(f"  {'condition':12s}" + "".join(f"{f'lag {m}':>10s}" for m in args.lags)
          + f"{'mean TE':>10s}{'mean dTE':>10s}")
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["condition"], r["planted_lag"])].append(r)
    for c in args.conditions:
        cells = ""
        for m in args.lags:
            g = by.get((c, m), [])
            cells += (f"{np.mean([x['correct'] for x in g]):10.2f}" if g
                      else f"{'-':>10s}")
        allg = [r for r in rows if r["condition"] == c]
        print(f"  {c:12s}{cells}{np.mean([r['te_max'] for r in allg]):10.4f}"
              f"{np.mean([r['dte_peak'] for r in allg]):10.4f}")
    print("\n  Expected: correct recovers the planted lag; incorrect is weaker;")
    print("  irrelevant and shuffled recover nothing. A high recovery rate for")
    print("  shuffled would mean the estimator is reading the embedding's own")
    print("  autocorrelation rather than any text->signal relationship.")




def window(start, W, K):
    """Width-W block of consecutive lags beginning at `start`, clipped to K."""
    start = max(1, min(start, K - W + 1))
    return list(range(start, start + W))


def design(emb, y, lags, l_own, K):
    """Predict y[t] from l_own of its own lags plus the text at `lags`."""
    T, m = len(y), max(K, l_own)
    yy = y[m:T]
    Z = np.column_stack([y[m - j:T - j] for j in range(1, l_own + 1)])
    if not lags:
        return Z, yy
    return np.column_stack([Z] + [emb[m - j:T - j] for j in lags]), yy


def ridge_mse(X, y, n_in, n_train, alphas):
    """Test MSE at the penalty chosen on a validation split cut from train."""
    from sklearn.linear_model import Ridge
    Xtr, ytr = X[:n_in], y[:n_in]
    Xva, yva = X[n_in:n_train], y[n_in:n_train]
    Xte, yte = X[n_train:], y[n_train:]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    best = (np.inf, alphas[0])
    for a in alphas:
        mdl = Ridge(alpha=a).fit((Xtr - mu) / sd, ytr)
        v = float(np.mean((mdl.predict((Xva - mu) / sd) - yva) ** 2))
        if v < best[0]:
            best = (v, a)
    mdl = Ridge(alpha=best[1]).fit((Xtr - mu) / sd, ytr)
    return float(np.mean((mdl.predict((Xte - mu) / sd) - yte) ** 2))


def forecast(args) -> None:
    """Stage 2 (CPU): is the DETECTED lag worth anything downstream?

    Reads the detected lag from stage 1's CSVs, so no refitting. Every arm
    gets a text window of the SAME width W -- same feature count, same model,
    same tuning -- so only the window's POSITION differs, exactly as in
    experiments/window_position.py. Arms:

        detected   [k_hat-W+1 .. k_hat]  the lag TENDE found
        naive_k1   [1 .. W]              the default, and what MMTT-Bench
                                         itself assumes natively
        random     a window at a random position, R draws -- guessing
        oracle     [m-W+1 .. m]          the planted lag
        all_lags   every lag 1..K        the kitchen sink, unequal width

    Improvement is against an own-past-only forecast of the same target, so a
    control condition carrying no information should score ~0 whatever lag it
    is handed.
    """
    import glob

    det = {}
    for f in sorted(glob.glob(str(args.out / "mmtt_*.csv"))):
        with open(f) as fh:
            rd = csv.DictReader(fh)
            # This glob also matches stage 2's OWN outputs (mmtt_forecast.csv,
            # mmtt_lag_curve.csv), which have no k_hat -- reading them raised
            # KeyError and made --forecast unrepeatable once it had been run.
            if not rd.fieldnames or "k_hat" not in rd.fieldnames:
                continue
            for r in rd:
                det[(r["condition"], int(r["planted_lag"]), int(r["seed"]))] = \
                    int(r["k_hat"])
    if not det:
        raise SystemExit(f"no stage-1 CSVs in {args.out}; run --detect first")
    print(f"loaded {len(det)} detected lags from stage 1\n")

    y, texts, _ = load_series()
    alphas = np.logspace(-4, 4, 17)
    widths = args.widths or list(range(1, args.max_k + 1))
    rows = []

    for cond in args.conditions:
        base = texts["correct"] if cond == "shuffled" else texts[cond]
        emb_full = encode(base, args.encoder)
        for lag in args.lags:
            for seed in range(args.seeds):
                if (cond, lag, seed) not in det:
                    continue
                rng = np.random.default_rng(1000 + seed)
                idx = rng.permutation(len(emb_full))
                E = reduce_dim(emb_full[idx] if cond == "shuffled" else emb_full,
                               args.forecast_dim, seed=seed)
                src, tgt = align(E, y, lag)
                tgt = tgt + rng.normal(0.0, args.dither, len(tgt))
                n_train = int(0.7 * len(tgt))
                n_in = int(0.8 * n_train)
                k_hat = det[(cond, lag, seed)]

                run = lambda lags: ridge_mse(
                    *design(src, tgt, lags, args.max_l, args.max_k),
                    n_in, n_train, alphas)
                bmse = run([])
                add = lambda arm, W, lags, mse: rows.append(dict(
                    condition=cond, planted_lag=lag, seed=seed, arm=arm,
                    width=W, k_hat=k_hat,
                    lags=";".join(map(str, lags)) if lags else "",
                    mse=mse, improvement_pct=100 * (bmse - mse) / bmse,
                    pca_dim=args.forecast_dim))
                add("own_past", 0, [], bmse)
                add("all_lags", args.max_k, list(range(1, args.max_k + 1)),
                    run(list(range(1, args.max_k + 1))))
                for W in widths:
                    for arm, start in (("detected", k_hat - W + 1),
                                       ("naive_k1", 1), ("oracle", lag - W + 1)):
                        lags = window(start, W, args.max_k)
                        add(arm, W, lags, run(lags))
                    for _ in range(args.random_draws):
                        lags = window(int(rng.integers(1, args.max_k - W + 2)),
                                      W, args.max_k)
                        add("random", W, lags, run(lags))
                print(f"  {cond:11s} lag={lag} seed{seed}: k_hat={k_hat} "
                      f"own-past MSE {bmse:.4f}", flush=True)

    out = args.out / "mmtt_forecast.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {out}")
    summarize_forecast(rows, args)


def summarize_forecast(rows, args):
    import collections
    ARMS = ["detected", "oracle", "naive_k1", "random", "all_lags"]
    mean = lambda v: float(np.mean(v)) if len(v) else float("nan")
    get = lambda **kw: [r["improvement_pct"] for r in rows
                        if all(r[k] == v for k, v in kw.items())]

    print("\n=== MSE improvement over own-past-only (%), WINDOW OF SIZE 1 ===")
    print("one text lag only, so the arms differ purely in WHICH lag\n")
    print(f"  {'condition':12s}{'lag':>4s}" + "".join(f"{a:>11s}" for a in ARMS))
    for cond in args.conditions:
        for m in args.lags:
            cells = ""
            for a in ARMS:
                W = args.max_k if a == "all_lags" else 1
                cells += f"{mean(get(condition=cond, planted_lag=m, arm=a, width=W)):10.1f}%"
            print(f"  {cond:12s}{m:4d}{cells}")

    print("\n=== detected minus naive_k1, at width 1 (pp) ===")
    print("  positive = finding the lag beat assuming lag 1\n")
    print(f"  {'condition':12s}" + "".join(f"{f'lag {m}':>10s}" for m in args.lags))
    for cond in args.conditions:
        cells = ""
        for m in args.lags:
            d = mean(get(condition=cond, planted_lag=m, arm="detected", width=1))
            n = mean(get(condition=cond, planted_lag=m, arm="naive_k1", width=1))
            cells += f"{d - n:+10.1f}"
        print(f"  {cond:12s}{cells}")
    print("\n  At planted lag 1 the two arms are the SAME feature, so the")
    print("  difference must be 0 -- a built-in check on the harness.")

    if len(set(r["width"] for r in rows)) > 2:
        print("\n=== width sweep on `correct`: does position stop mattering? ===")
        print(f"  {'lag':>4s}{'W':>4s}{'detected':>11s}{'naive_k1':>11s}"
              f"{'random':>11s}{'k=1 has m':>11s}")
        for m in args.lags:
            for W in sorted({r["width"] for r in rows if r["width"] > 0}):
                d = mean(get(condition="correct", planted_lag=m, arm="detected", width=W))
                n = mean(get(condition="correct", planted_lag=m, arm="naive_k1", width=W))
                rd = mean(get(condition="correct", planted_lag=m, arm="random", width=W))
                print(f"  {m:4d}{W:4d}{d:10.1f}%{n:10.1f}%{rd:10.1f}%"
                      f"{('yes' if W >= m else 'no'):>11s}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    p.add_argument("--lags", type=int, nargs="+", default=[1, 2, 3, 5])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--max-l", type=int, default=3)
    p.add_argument("--dim", type=int, default=4,
                   help="PCA dimension the 768-d embedding is reduced to")
    p.add_argument("--encoder", default=DEFAULT_ENCODER,
                   help="sentence-transformers model, or 'tfidf' for the fallback")
    p.add_argument("--dither", type=float, default=0.02,
                   help="sd of Gaussian jitter added to the quantised target")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--widths", type=int, nargs="+", default=None,
                   help="text-window widths for --forecast (default 1..max_k)")
    p.add_argument("--random-draws", type=int, default=5)
    p.add_argument("--forecast-dim", type=int, default=16,
                   help="PCA dimension for stage 2. Deliberately higher than "
                        "--dim: detection and forecasting have different "
                        "sample budgets (see the module docstring)")
    p.add_argument("--reverse", action="store_true",
                   help="estimate TE(signal -> text) instead of "
                        "TE(text -> signal), for the direction test")
    p.add_argument("--detect", action="store_true", help="stage 1 (GPU)")
    p.add_argument("--forecast", action="store_true", help="stage 2 (CPU)")
    p.add_argument("--tag", default="", help="suffix for this shard's CSV")
    p.add_argument("--out", type=Path, default=Path("results/mmtt/main"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.detect or args.forecast):
        args.detect = True
    if args.detect:
        detect(args)
    if args.forecast:
        forecast(args)


if __name__ == "__main__":
    main()
