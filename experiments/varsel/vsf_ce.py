"""ChronoEpilogi and GroupLasso through the authors' code on the FULL candidate sets of Traffic and Electricity
(their real-data settings: ARDL, constant trend, Pearson, likelihood-ratio test, max_features 50, valid_obs_param_ratio
1), window W = 24. Threshold grid as theirs plus 1.0 (forward order up to max_features). Run in their pinned venv:

    <scratch>/cevenv/bin/python experiments/varsel/vsf_ce.py --repo <scratch>/ChronoEpilogi --which chronoepilogi
"""
from __future__ import annotations
import argparse, json, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import vsf_common as c

THRESH = [1e-20, 1e-10, 1e-7, 1e-5, 1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 1.0]
GL_REG = np.logspace(-4, 0, 9).tolist()


def run(args):
    repo, ds, t, which = args
    warnings.filterwarnings("ignore")
    sys.path.insert(0, repo)
    from baselines.feature_selection import ChronOMP, GroupLasso
    out_f = c.RESULTS / ds / f"ce_{which}_t{t}.json"
    if out_f.exists():
        return f"{ds} t{t} {which}: cached"
    D = np.asarray(c.load(ds)); ntr = c.n_train(len(D), ds)
    cols = [t] + c.candidates(ds, t)
    df = pd.DataFrame(D[:ntr, cols], columns=[str(x) for x in cols])
    out = {}
    t0 = time.time()
    if which == "chronoepilogi":
        for th in THRESH:
            hp = {"model": "ARDL", "fs.lags": c.W, "order": c.W, "trend": "c", "association": "Pearson", "significance_threshold": th,
                  "method": "lr-test", "max_features": 50, "valid_obs_param_ratio": 1.0}
            s0 = time.time(); sel = ChronOMP(ChronOMP._complete_config_from_parameters(hp), str(t)); sel.fit(df)
            out[str(th)] = {"selected": [int(v) for v in sel.get_selected_features() if int(v) != t], "sec": time.time() - s0}
    else:
        for reg in GL_REG:
            hp = {"fs.lags": c.W, "group_reg": reg, "l1_reg": 0.0, "n_iter": 100, "tol": 1e-5}
            s0 = time.time(); sel = GroupLasso(GroupLasso._complete_config_from_parameters(hp), str(t)); sel.fit(df)
            out[str(reg)] = {"selected": [int(v) for v in (sel.get_selected_features() or []) if int(v) != t], "sec": time.time() - s0}
    out_f.parent.mkdir(parents=True, exist_ok=True); out_f.write_text(json.dumps(out))
    return f"{ds} t{t} {which}: sizes {[len(v['selected']) for v in out.values()]} in {time.time() - t0:.0f}s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--which", nargs="+", default=["chronoepilogi", "grouplasso"])
    a = ap.parse_args()
    jobs = [(a.repo, ds, t, w) for w in a.which for ds in c.DATASETS for t in c.targets(ds)]
    with Pool(a.procs) as p:
        for line in p.imap_unordered(run, jobs):
            print(line, flush=True)
