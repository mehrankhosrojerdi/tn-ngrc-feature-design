#!/usr/bin/env python3
"""
Double scroll: the article's NG-RC (Gauthier et al. 2021, Eq. 10) on the cases of the linear-bond
sweep (run_linear_bond.py), as a second baseline next to the quadratic NG-RC.

Library: odd in the state, as the double scroll -- the window entries (linear part) and all their
cubic monomials x_i x_j x_l (i <= j <= l); no constant, no quadratic terms (62 features at k = 1,
the article's window of two points).  Each column is scaled by its standard deviation over the
fit pairs (not centred: centring breaks the odd symmetry).  Everything else is the sweep's: the
variable-major window of k delays, the same windows, the relative ridge beta * trace(F F^T) / p
chosen by the same walk-forward (run_linear_bond.select_beta), a 200 t.u. free run, the VPT at
theta = 0.2, 0.4, 0.6, 0.8.  The ridge is solved in the dual (the kernel of the n <= 800 fit
pairs), so k = 20 (43 743 features) stays cheap.

    python run_cubic_ngrc.py --kmin 1 --kmax 20 --procs 8
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, "src")))
import run_linear_bond as RLB                                         # noqa: E402  protocol, truth, select_beta
import ngrc_model as ngrc                                             # noqa: E402  the cubic NG-RC (src)

OUT = os.path.join(HERE, os.pardir, "DS-data", "cluster_results_cubic_ngrc")


_TRAJ = None


def run_case(job):
    global _TRAJ
    k, w = job
    if _TRAJ is None:
        _TRAJ = RLB.load_truth(RLB.TRUTH)
    traj = _TRAJ
    name = f"k{k:02d}_w{w:02d}"
    if os.path.exists(os.path.join(OUT, name + ".json")):
        return name, None
    t0 = time.time()
    p = RLB.case_plan(k, w)
    L, tsp, tep, ttp, n_val = p["L"], p["tsp"], p["tep"], p["ttp"], p["n_val"]
    X = RLB.embed(traj, L)
    truth = traj[:, tep - 1: tep - 1 + ttp]
    sel = RLB.select_beta([(ngrc.cubic_path(X, RLB.N, L, fs, fe, n_val), traj[:, fe - 1:fe - 1 + n_val])
                          for fs, fe in p["fits"]])
    ng = ngrc.cubic_path(X, RLB.N, L, tsp, tep, ttp)
    pred = ng(sel["beta"])
    out = dict(name=name, k=k, window=w, window_len=L, n_features=int(ng.n_features), beta=sel["beta"],
               beta_at_edge=sel["at_edge"], vpt_val=sel["vpt_val"], vpt=RLB.vpts(truth, pred),
               finite=bool(np.isfinite(pred).all()), train_start=p["train_start"], train_end=p["train_end"],
               sec=round(time.time() - t0, 1))
    with np.errstate(over="ignore", invalid="ignore"):
        RLB._atomic(os.path.join(OUT, name + ".npz"), lambda fh: np.savez(fh, pred=np.asarray(pred, np.float32)), mode="wb")
    RLB._atomic(os.path.join(OUT, name + ".json"), lambda fh: json.dump(out, fh, indent=1, default=float))
    return name, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kmin", type=int, default=1)
    ap.add_argument("--kmax", type=int, default=20)
    ap.add_argument("--windows", default="0-19")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    lo, hi = map(int, a.windows.split("-"))
    jobs = [(k, w) for k in range(a.kmax, a.kmin - 1, -1) for w in range(lo, hi + 1)]   # large k first
    t0 = time.time()
    with Pool(a.procs) as pool:
        for name, out in pool.imap_unordered(run_case, jobs):
            if out is not None:
                print(f"{name}: {out['n_features']} features, beta {out['beta']:.1e}, VPT(0.4) {out['vpt'][0.4]:.2f} t.u., "
                      f"finite {out['finite']}, {out['sec']:.0f} s  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
