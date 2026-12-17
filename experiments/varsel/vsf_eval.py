"""Evaluate variable selectors on ChronoEpilogi's full Traffic and Electricity problems.

Every selector chooses from ALL other series; every selection is scored by the same forecasters (ridge and gradient
boosting on the target's own W lags plus W lags of each selected series), trained on the first 70% and scored by R^2 on
the last 30%, one step ahead.

  budget  R^2 with the B top-ranked series. Rankings: ATEMPO pairwise TE (published model), training correlation,
          ChronoEpilogi forward order, GroupLasso entry order, a greedy ridge wrapper on an inner validation split
          (ceiling), random (mean of 20 draws).
  auto    each method chooses its own number of series: ChronoEpilogi (threshold) and GroupLasso (regularisation) tuned
          on the inner validation split, as in their paper; ATEMPO and correlation with the budget tuned the same way;
          ATEMPO also with its own null rule (TE above the largest shifted-source null). Reported against own past only
          and against all series.

Targets with missing selector outputs are evaluated on whatever is present and flagged.

    uv run python experiments/varsel/vsf_eval.py [--datasets traffic electricity] [--targets ...]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
import vsf_common as c

BUDGETS = [1, 2, 3, 5, 10, 20, 50]
GB_BUDGETS = [1, 5, 20]
WRAPPER_MAX = 10
LAM = 10.0
N_RANDOM = 20
ATEMPO = "ATEMPO, pairwise TE (published model)"


def ridge_fit_predict(Xtr, ytr, Xte, lam=LAM):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    A = (Xtr - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    return ((Xte - mu) / sd) @ w + ytr.mean()


def r2(y, p):
    return float(1 - np.mean((y - p) ** 2) / np.var(y))


def eval_target(ds, t):
    D = np.asarray(c.load(ds)); T = len(D); ntr = c.n_train(T, ds)
    cands = c.candidates(ds, t)
    idx = np.arange(c.W - 1, T - c.H); y = D[idx + c.H, t]
    lagged = lambda v: np.stack([D[idx - j, v] for j in range(c.W)], 1)
    cache = {}
    def block(v):
        if v not in cache:
            cache[v] = lagged(v).astype(np.float32)
        return cache[v]
    feats = lambda vs: np.concatenate([block(v) for v in [t] + list(vs)], 1)
    tr = idx + c.H < ntr; te = idx >= ntr
    tri = np.flatnonzero(tr); cut = idx[tri[int(0.8 * len(tri))]]
    itr = tr & (idx < cut); iva = tr & (idx >= cut)

    def score(vs, model="ridge", split=None):
        a, b = split if split is not None else (tr, te)
        X = feats(vs)
        if model == "ridge":
            return r2(y[b], ridge_fit_predict(X[a], y[a], X[b]))
        m = HGB(max_iter=200, learning_rate=0.08, random_state=0).fit(X[a], y[a])
        return r2(y[b], m.predict(X[b]))
    val = lambda vs: score(vs, "ridge", (itr, iva))

    flags = []
    # ATEMPO ranking from the per-target CSV
    f = c.RESULTS / ds / f"t{t}.csv"
    atempo, nulls = None, []
    if f.exists():
        df = pd.read_csv(f)
        real = df[df.null == "real"].drop_duplicates("src").set_index("src").te
        nulls = df[df.null == "null"].te.tolist()
        if len(real) == len(cands):
            atempo = real.sort_values(ascending=False).index.astype(int).tolist()
        else:
            flags.append(f"ATEMPO incomplete ({len(real)}/{len(cands)})")
    rank = {ATEMPO: atempo, "correlation": c.corr_order(D, t, ds)}
    ce_f, gl_f = c.RESULTS / ds / f"ce_chronoepilogi_t{t}.json", c.RESULTS / ds / f"ce_grouplasso_t{t}.json"
    ce = json.loads(ce_f.read_text()) if ce_f.exists() else None
    gl = json.loads(gl_f.read_text()) if gl_f.exists() else None
    if ce:
        rank["ChronoEpilogi (forward order)"] = ce["1.0"]["selected"]
    else:
        flags.append("ChronoEpilogi missing")
    if gl:
        order = []
        for reg in sorted(gl, key=float, reverse=True):
            for s in gl[reg]["selected"]:
                if s not in order:
                    order.append(s)
        rank["GroupLasso (entry order)"] = order
    else:
        flags.append("GroupLasso missing")
    chosen = []
    for _ in range(WRAPPER_MAX):
        chosen.append(max([s for s in cands if s not in chosen], key=lambda s: val(chosen + [s])))
    rank["greedy wrapper (ridge, validation)"] = list(chosen)

    rows, auto_rows, orders = [], [], []
    own = {m: score([], m) for m in ("ridge", "gb")}
    full = {"ridge": score(cands, "ridge")}
    full["gb"] = score(cands, "gb")
    for m in ("ridge", "gb"):
        rows.append(dict(dataset=ds, target=t, model=m, selector="own past only", budget=0, r2=own[m]))
        rows.append(dict(dataset=ds, target=t, model=m, selector="all series", budget=len(cands), r2=full[m]))
    for name, order in rank.items():
        if not order:
            continue
        orders.append(dict(dataset=ds, target=t, selector=name, top10=" ".join(map(str, order[:10]))))
        for B in BUDGETS:
            if len(order) < B:
                continue
            rows.append(dict(dataset=ds, target=t, model="ridge", selector=name, budget=B, r2=score(order[:B])))
            if B in GB_BUDGETS:
                rows.append(dict(dataset=ds, target=t, model="gb", selector=name, budget=B, r2=score(order[:B], "gb")))
    rng = np.random.default_rng(1)
    for B in BUDGETS:
        rows.append(dict(dataset=ds, target=t, model="ridge", selector="random", budget=B,
                         r2=float(np.mean([score(rng.choice(cands, B, replace=False).tolist()) for _ in range(N_RANDOM)]))))

    tuned = lambda sets: max(sets, key=val)
    auto = {}
    if ce:
        auto["ChronoEpilogi (threshold tuned on validation)"] = tuned([v["selected"] for v in ce.values()] + [[]])
    if gl:
        auto["GroupLasso (regularisation tuned on validation)"] = tuned([v["selected"] for v in gl.values() if len(v["selected"]) <= 100] + [[]])
    co = rank["correlation"]
    auto["correlation (budget tuned on validation)"] = tuned([co[:B] for B in range(0, 51)])
    if atempo:
        auto["ATEMPO (budget tuned on validation)"] = tuned([atempo[:B] for B in range(0, 51)])
        if nulls:
            te_real = pd.read_csv(f).query("null == 'real'").drop_duplicates("src").set_index("src").te
            auto["ATEMPO (TE above its largest null)"] = [s for s in atempo if te_real[s] > max(nulls)][:100]
    for name, vs in auto.items():
        for m in ("ridge", "gb"):
            auto_rows.append(dict(dataset=ds, target=t, model=m, selector=name, size=len(vs), r2=score(vs, m), own=own[m], full=full[m]))
    return rows, auto_rows, orders, flags


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--datasets", nargs="+", default=list(c.DATASETS)); ap.add_argument("--targets", type=int, nargs="*")
    a = ap.parse_args()
    R, A, O = [], [], []
    for ds in a.datasets:
        for t in (a.targets or c.targets(ds)):
            t0 = time.time()
            r, au, o, flags = eval_target(ds, t)
            R += r; A += au; O += o
            print(f"{ds} t{t}: done in {(time.time() - t0) / 60:.1f} min {'; '.join(flags)}", flush=True)
            pd.DataFrame(R).to_csv(c.RESULTS / "budget.csv", index=False); pd.DataFrame(A).to_csv(c.RESULTS / "auto.csv", index=False)
            pd.DataFrame(O).to_csv(c.RESULTS / "orders.csv", index=False)
    res, auto = pd.DataFrame(R), pd.DataFrame(A)
    pd.set_option("display.width", 220)
    for ds in a.datasets:
        for m in ("ridge", "gb"):
            sub = res[(res.dataset == ds) & (res.model == m)]
            print(f"\n{ds}, {m}: mean test R^2 over {sub.target.nunique()} targets, by selector and number of selected series")
            print(sub.pivot_table(index="selector", columns="budget", values="r2").round(3).to_string())
            au = auto[(auto.dataset == ds) & (auto.model == m)].groupby("selector").agg(size=("size", "mean"), r2=("r2", "mean"), own=("own", "mean"), full=("full", "mean"))
            au["share of all-series gain"] = (au.r2 - au.own) / (au.full - au.own)
            au["reduction of inputs"] = 1 - au["size"] / c.DATASETS[ds]
            print(f"\n{ds}, {m}: each method choosing its own number of series"); print(au.round(3).to_string())


if __name__ == "__main__":
    main()
