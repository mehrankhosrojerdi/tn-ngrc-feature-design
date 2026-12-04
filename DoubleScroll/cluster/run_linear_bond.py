#!/usr/bin/env python3
"""
Double scroll: TN-NG-RC (src/tnngrc_model.py, started at NG-RC of src/ngrc_model.py)
against NG-RC over the sweep of the delay depth: k = 1 ... 20 delays x 20 windows = 400 cases.

Per case (k, window):
  0. Truth: the stored RK45 (rtol = atol = 1e-12) trajectory of the sweep (--truth), sampled every
     dt = 0.25; never integrated again.
  1. NG-RC: the window holds x_t ... x_{t-k dt} of V1, V2 and I (L = k + 1 points per variable,
     d = 3L entries, variable-major).  Quadratic library: the constant, the d entries and all their
     squares and pairwise products, 1 + d + d(d + 1)/2 columns (28 at k = 1, 2080 at k = 20), each
     standardised on the training data; ridge beta by walk-forward validation (3 blocks of 25 t.u.,
     grid 1e-14 ... 1 and a quarter-decade refinement; ranked by the mean validation VPT at
     theta = 0.4, then by the NRMSE area, then by the larger beta); W_out = the ridge solution.
  2. TN-NG-RC at NG-RC: one site per window entry, z-scored, local map (1, z, z^2); chi = d + 2
     (8 at k = 1, 65 at k = 20); the cores of the pdf construction; B = M W^T: TN-NG-RC equals NG-RC
     (checked: features, increments, free run).
  3. Training at NG-RC's lambda (tnngrc_model.train_alternating): rounds of {100 SGD steps on the
     cores with B fixed, B = the exact ridge solution}; a round that raises the objective is undone;
     stop when it improves by less than --tol over --patience rounds, after --max-rounds (1500), or
     at the time budget.
  4. Free runs of 200 t.u. (800 steps) from the last training input; VPT = the time until the NRMSE
     first exceeds theta (a non-finite step counts as a crossing), theta = 0.2, 0.4, 0.6, 0.8, for
     NG-RC, the TN at the start and the trained TN (also at saved rounds).

Window w trains on [100 + 10 w, 300 + 10 w] t.u. (800 pairs).

Output: <outdir>/kXX_wYY.json (scores, settings, convergence) and .npz (test truth and free runs as
float32, trained A and B, B0, M, the readout matrices, the training history).
<outdir>/config.json fixes the variant.  A group (one array task on the cluster) is one k with its
20 windows: --group g runs k = 20 - g (the largest k first).

    python run_linear_bond.py --check
    python run_linear_bond.py --cases 1:0 6:3                          # k:window, locally
    python run_linear_bond.py --group 0 --workers 10 --device cuda --outdir ../DS-data/cluster_results_tnngrc
    python run_linear_bond.py --status --outdir ../DS-data/cluster_results_tnngrc
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, "src")))

import torch                                                          # noqa: E402
import ngrc_model as ngrc                                             # noqa: E402  NG-RC (src)
import tnngrc_model as tnn                                            # noqa: E402  TN-NG-RC from NG-RC (src)

# ============================= system and protocol =============================
N = 3                           # V1, V2, I
DT = 0.25                       # sampling step of the stored trajectory
RTOL = 1e-12                    # its RK45 tolerance (rtol = atol)
LYAP = 7.81                     # Lyapunov time of the double scroll (Gauthier et al.), t.u.
K_GRID = list(range(1, 21))     # delays
N_WIN = 20
TRAIN_START0, WIN_STEP, TRAIN_WIDTH = 100.0, 10.0, 200.0   # window w trains on [100 + 10 w, 300 + 10 w]
TESTTIME, TAIL_BUF = 200.0, 5.0                            # free run and margin, t.u.
T_MAX = TRAIN_START0 + WIN_STEP * (N_WIN - 1) + TRAIN_WIDTH + TESTTIME + TAIL_BUF
VPT_THR = 0.4                   # validation threshold
THRS = (0.2, 0.4, 0.6, 0.8)
VAL_TU, VAL_BLOCKS = 25.0, 3    # walk-forward blocks: length (t.u.) and number
NRMSE_CAP = 10.0                # cap of the tie-breaking error area
BETA_GRID = [10.0 ** e for e in range(-14, 1)]      # relative ridge: 1e-14 ... 1
REFINE_HALFWIDTH, REFINE_STEP = 0.5, 0.25           # +-0.5 decade in quarter decades
SGD = dict(sgd_steps=100, lr0=1e-5, momentum=0.9, clip=1.0, batch_size=256)
SNAP_ROUNDS = (10, 25, 50, 100, 200, 500, 1000, 1500)
RESULTS = os.path.join(HERE, os.pardir, "DS-data")
TRUTH = os.path.join(RESULTS, "truth.npz")


def load_truth(path):
    """The sweep's stored trajectory (3, T); refuse to integrate a new one (it would differ from the
    stored sweeps' and between machines)."""
    if not os.path.exists(path):
        sys.exit(f"no truth file {path}: copy DoubleScroll/DS-data/truth.npz")
    z = np.load(path)
    assert float(z["dt"]) == DT and float(z["rtol"]) == RTOL and float(z["t_max"]) >= T_MAX - 1e-9, \
        f"{path} is not the sweep's truth (dt, rtol or t_max differ)"
    return np.ascontiguousarray(z["traj"])


def heads(L):
    """Rows of the current state in the variable-major window."""
    return np.arange(N) * L


def embed(U, L):
    """Variable-major window (3L, T) of the trajectory U (3, T): row var L + d holds U[var, t - d]."""
    return ngrc.delay_embedding(U.T, N, L)[0]


def val_blocks(L, tsp, trp, n_val, n_blocks=VAL_BLOCKS):
    """Walk-forward (fit_start, fit_end), newest first: every fit holds exactly trp pairs and the
    block scored after it lies inside the training window."""
    out = []
    for j in range(1, n_blocks + 1):
        fs = tsp - j * n_val
        if fs - L < 0:
            break
        out.append((fs, fs + trp))
    return out


def case_plan(k, w):
    """Windows and walk-forward fits of case (k delays, window w); L = k + 1 points per variable."""
    L = k + 1
    train_start = TRAIN_START0 + WIN_STEP * w
    train_end = train_start + TRAIN_WIDTH
    tsp, tep = int(round(train_start / DT)), int(round(train_end / DT))
    n_val = max(8, int(round(VAL_TU / DT)))
    return dict(k_label=k, L=L, k=L, w=w, name=f"k{k:02d}_w{w:02d}", train_start=train_start,
                train_end=train_end, tsp=tsp, tep=tep, trp=tep - tsp, ttp=int(round(TESTTIME / DT)),
                n_val=n_val, fits=val_blocks(L, tsp, tep - tsp, n_val))


def nrmse_of(truth, pred):
    norm = np.sqrt((truth.std(axis=1) ** 2).mean())
    with np.errstate(all="ignore"):
        return np.sqrt(((truth - pred) ** 2).mean(axis=0)) / norm


def vpt_of(nrmse, thr=VPT_THR):
    """Time to the first crossing of thr; a non-finite step counts as a crossing."""
    nr = np.nan_to_num(np.asarray(nrmse, dtype=float), nan=np.inf, posinf=np.inf)
    if nr[0] > thr:
        return 0.0
    if not np.any(nr > thr):
        return len(nr) * DT
    return int(np.argmax(nr > thr)) * DT


def area_of(nrmse):
    return float(np.mean(np.clip(np.nan_to_num(nrmse, nan=NRMSE_CAP, posinf=NRMSE_CAP,
                                               neginf=NRMSE_CAP), 0.0, NRMSE_CAP)))


def vpts(truth, pred):
    nr = nrmse_of(truth, pred)
    return {thr: float(vpt_of(nr, thr)) for thr in THRS}


def _argbest(trace):
    """Highest mean validation VPT, then the smallest error area, then the larger beta."""
    prim = np.array([t["vpt"] for t in trace])
    area = np.array([t["area"] for t in trace])
    logb = np.log10([t["beta"] for t in trace])
    return int(np.lexsort((-logb, area, -prim))[0])


def select_beta(paths):
    """Walk-forward ridge from (rollout, truth) pairs, one per validation block: BETA_GRID, then a
    quarter-decade refinement around the coarse winner."""
    seen = {}

    def score(b):
        b = float(b)
        if b not in seen:
            nr = [nrmse_of(tr, roll(b)) for roll, tr in paths]
            v = [vpt_of(x) for x in nr]
            seen[b] = dict(beta=b, vpt=float(np.mean(v)), area=float(np.mean([area_of(x) for x in nr])),
                           vpt_blocks=v)

    for b in BETA_GRID:
        score(b)
    lo, hi = np.log10(min(BETA_GRID)), np.log10(max(BETA_GRID))
    trace = list(seen.values())
    c = np.log10(trace[_argbest(trace)]["beta"])
    have = {round(np.log10(t["beta"]), 6) for t in trace}
    n = int(round(REFINE_HALFWIDTH / REFINE_STEP))
    for j in range(-n, n + 1):
        e = c + j * REFINE_STEP
        if lo - 1e-9 <= e <= hi + 1e-9 and round(e, 6) not in have:
            score(10.0 ** e)
    trace = sorted(seen.values(), key=lambda t: t["beta"])
    i = _argbest(trace)
    lb_ = np.log10(trace[i]["beta"])
    return dict(beta=trace[i]["beta"], vpt_val=trace[i]["vpt"], area=trace[i]["area"],
                at_edge=bool(lb_ <= lo + 1e-9 or lb_ >= hi - 1e-9), trace=trace)


# ============================= helpers ========================================
def _run_diff(a, b, n, bound=100.0):
    """Largest |a - b| over the first n steps while b is finite and |b| <= bound."""
    ok = np.all(np.isfinite(b[:, :n]) & (np.abs(b[:, :n]) <= bound), axis=0)
    m = int(np.argmin(ok)) if not ok.all() else n
    return float(np.abs(a[:, :m] - b[:, :m]).max()) if m else float("nan")


def _atomic(path, write, mode="w"):
    """Write through a temporary file in the same folder, then rename."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, mode) as fh:
        write(fh)
    os.replace(tmp, path)


def fix_config(outdir, cfg):
    """The first run writes <outdir>/config.json; every later run must use the same variant."""
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "config.json")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        with os.fdopen(fd, "w") as fh:
            json.dump(cfg, fh, indent=1, sort_keys=True)
        return
    except FileExistsError:
        pass
    for _ in range(50):
        try:
            with open(path) as fh:
                old = json.load(fh)
            break
        except ValueError:
            time.sleep(0.2)
    if json.loads(json.dumps(cfg)) != old:
        sys.exit(f"{path} holds another variant:\n  {old}\nthis run:\n  {cfg}\nuse another --outdir")


def variant(a):
    return dict(method="tnngrc_exact_ngrc_start", system="double_scroll",
                k="delays (window length k + 1)", local_map="(1, z, z^2)", chi="3(k+1)+2",
                ngrc="quadratic, all monomials of degree <= 2 of the window, standardised",
                max_rounds=a.max_rounds, tol=a.tol, patience=a.patience, a_dtype=a.a_dtype, **SGD)


def _avoid_isolated():
    """Move this process (and the workers it starts) onto the CPUs of its allocation that the
    kernel load-balances (some cluster nodes isolate CPUs)."""
    if not hasattr(os, "sched_getaffinity"):
        return
    allowed = os.sched_getaffinity(0)
    try:
        with open("/sys/devices/system/cpu/isolated") as fh:
            iso = set()
            for part in fh.read().strip().split(","):
                if part:
                    lo, _, hi = part.partition("-")
                    iso.update(range(int(lo), int(hi or lo) + 1))
    except OSError:
        iso = set()
    usable = allowed - iso
    if usable and usable != allowed:
        os.sched_setaffinity(0, usable)


# ============================= one case ======================================
def run_case(k, w, outdir, a, traj, device=None, deadline=None, quiet=False):
    t0 = time.time()
    p = case_plan(k, w)
    L, tsp, tep, ttp, n_val = p["L"], p["tsp"], p["tep"], p["ttp"], p["n_val"]
    X = embed(traj, L)
    truth = traj[:, tep - 1: tep - 1 + ttp]

    # 1. NG-RC (quadratic library), walk-forward ridge
    sel = select_beta([(ngrc.ngrc_path(X, N, L, fs, fe, n_val), traj[:, fe - 1:fe - 1 + n_val])
                       for fs, fe in p["fits"]])
    beta = sel["beta"]
    ng = ngrc.ngrc_path(X, N, L, tsp, tep, ttp)
    pred_ng = ng(beta)
    W, lam = ng.last_W, beta * ng.norm

    # 2. TN-NG-RC at NG-RC
    prep = tnn.prepare(traj.T, N, L, tsp, tep - tsp)
    model = tnn.Model(prep, ng)
    A0, B0 = tnn.pdf_cores(model.d), W.T.copy()
    F0 = model.features(A0, prep["P"])
    pred_t0 = model.rollout(A0, B0, ttp)
    check = dict(feat=float(np.abs(F0 - ng.F[None]).max()),
                 incr=float(np.abs(model.predict(F0, B0) - ng.F @ W.T).max()),
                 run_25tu=_run_diff(pred_t0, pred_ng, int(25 / DT)),
                 **tnn.ridge_check(model, A0, B0, lam, device))
    del F0

    # 3. training: SGD on A, exact B, until convergence
    t1 = time.time()
    tr = tnn.train_alternating(model, A0, B0, lam, **SGD, max_rounds=a.max_rounds, tol=a.tol,
                               patience=a.patience, snap_rounds=SNAP_ROUNDS,
                               log_every=0 if quiet else 25, tag=p["name"], deadline=deadline,
                               dtype=getattr(torch, a.a_dtype), n_par=a.threads, device=device)
    t_train = time.time() - t1

    # 4. free runs and scores
    pred_tn = model.rollout(tr["A"], tr["B"], ttp)
    best = np.minimum.accumulate(tr["hist"][:, 3]) / tr["J0"]
    ck = {str(s): dict(vpt=vpts(truth, model.rollout(A, B, ttp)), J=float(best[s]),
                       train_mse=tnn.mse(model, A, B))
          for s, (A, B) in sorted(tr["snaps"].items())}
    out = dict(name=p["name"], k=k, window_len=L, window=w, dt=DT,
               train_start=p["train_start"], train_end=p["train_end"], chi=model.chi,
               n_features=int(ng.F.shape[1]), n_params_A=int(A0.size), beta=beta, lam=lam,
               beta_at_edge=sel["at_edge"], vpt_val=sel["vpt_val"], check=check,
               J0=tr["J0"], J=tr["J"], rounds=tr["rounds"], why=tr["why"],
               converged=tr["converged"], n_rejected=int((tr["hist"][1:, 2] == 0).sum()),
               train_mse0=tnn.mse(model, A0, B0), train_mse=tnn.mse(model, tr["A"], tr["B"]),
               dA=float(np.linalg.norm(tr["A"] - A0) / np.linalg.norm(A0)),
               vpt_ngrc=vpts(truth, pred_ng), vpt_tn0=vpts(truth, pred_t0),
               vpt_tn=vpts(truth, pred_tn), checkpoints=ck, sec_parts=tr["sec"],
               sec_train=round(t_train, 1), sec=round(time.time() - t0, 1), host=os.uname()[1],
               device=str(device or "cpu"))

    def f32(x):                                # a blown-up free run becomes inf: fine
        with np.errstate(over="ignore", invalid="ignore"):
            return np.asarray(x, dtype=np.float32)

    _atomic(os.path.join(outdir, p["name"] + ".npz"), lambda fh: np.savez(
        fh, truth=f32(truth), pred_ngrc=f32(pred_ng), pred_tn0=f32(pred_t0), pred_tn=f32(pred_tn),
        hist=tr["hist"], A=tr["A"], B=tr["B"], B0=B0, M=model.M,
        readout_matrices=model.readout_matrices(tr["B"]), x_mu=prep["x_mu"], x_sd=prep["x_sd"],
        beta=beta, lam=lam, k=k, window_len=L), mode="wb")
    _atomic(os.path.join(outdir, p["name"] + ".json"),        # last: marks the case done
            lambda fh: json.dump(out, fh, indent=1, default=float))
    return out


# ============================= self-test =====================================
def check(traj, device=None):
    """The model's self-test, then at k = 1 and k = 6 (window 0): the start equals NG-RC and two
    training rounds lower the objective (on ``device`` too, if given)."""
    ok = tnn.selftest(device=device)
    for k in (1, 6):
        t0 = time.time()
        p = case_plan(k, 0)
        L = p["L"]
        ng = ngrc.ngrc_path(embed(traj, L), N, L, p["tsp"], p["tep"], 120)
        pred_ng = ng(1e-6)
        prep = tnn.prepare(traj.T, N, L, p["tsp"], p["trp"])
        model = tnn.Model(prep, ng)
        A0, B0 = tnn.pdf_cores(model.d), ng.last_W.T.copy()
        F0 = model.features(A0, prep["P"])
        inc_tr = np.einsum("ibc,incb->ni", model.readout_matrices(B0), model.environments(A0, prep["P"]))
        errs = dict(features=np.abs(F0 - ng.F[None]).max(),
                    trace_readout=np.abs(inc_tr - ng.F @ B0).max() / max(1.0, np.abs(ng.F @ B0).max()),
                    free_run_25tu=_run_diff(model.rollout(A0, B0, 120), pred_ng, 100))
        tr = tnn.train_alternating(model, A0, B0, 1e-6 * ng.norm, max_rounds=2, n_par=2, device=device, **SGD)
        print(f"  k = {k} (chi {model.chi}, {ng.F.shape[1]} features): " + ", ".join(
            f"{x} {v:.1e}" for x, v in errs.items()) + f"; 2 rounds J/J0 {tr['J'] / tr['J0']:.3f}; "
            f"{time.time() - t0:.1f} s")
        ok &= (errs["features"] < 1e-11 and errs["trace_readout"] < 1e-9
               and errs["free_run_25tu"] < 1e-6 and tr["J"] <= tr["J0"])
    print("check passed" if ok else "CHECK FAILED")
    return ok


# ============================= driver ========================================
def status(outdir):
    """Cases done, and the groups (g = 20 - k) with missing cases: the --array list."""
    done = {(k, w) for k in K_GRID for w in range(N_WIN)
            if os.path.exists(os.path.join(outdir, f"k{k:02d}_w{w:02d}.json"))}
    groups = [K_GRID[-1] - k for k in reversed(K_GRID) if any((k, w) not in done for w in range(N_WIN))]
    print(f"{len(done)}/{len(K_GRID) * N_WIN} cases done in {outdir}")
    print("groups with missing cases (--array):", ",".join(map(str, groups)) or "none")


def report(res):
    print(f"\n{'case':10}{'chi':>5}{'beta':>9} | VPT θ=0.4: {'NG-RC':>7}{'TN start':>9}{'TN trained':>11} |"
          f" {'J/J0':>7}{'rounds':>7} stop   check(feat, incr, run25)   time")
    for r in res:
        f = lambda d: d.get(0.4, d.get("0.4", np.nan))
        print(f"{r['name']:10}{r['chi']:5d}{r['beta']:9.1e} | {'':11}{f(r['vpt_ngrc']):7.2f}"
              f"{f(r['vpt_tn0']):9.2f}{f(r['vpt_tn']):11.2f} | {r['J'] / r['J0']:7.4f}{r['rounds']:7d}"
              f" {r['why']:6} {r['check']['feat']:.0e} {r['check']['incr']:.0e} "
              f"{r['check']['run_25tu']:.0e}   {r['sec']:.0f} s")


_TRAJ = None


def _job(job):
    global _TRAJ
    (k, w), outdir, a, device = job
    torch.set_num_threads(1 if device else a.threads)
    if a.end is not None and time.time() > a.end - 1800:      # too late to start a case
        return None
    if _TRAJ is None:
        _TRAJ = load_truth(a.truth)
    deadline = None if a.end is None else a.end - 600
    return run_case(k, w, outdir, a, _TRAJ, device=device, deadline=deadline, quiet=a.workers > 1)


def devices(device):
    """'cuda' -> every visible GPU (cuda:0, cuda:1, ...); otherwise [device]."""
    if device == "cuda":
        return [f"cuda:{g}" for g in range(max(1, torch.cuda.device_count()))]
    return [device]


def run_cases(cases, outdir, a):
    """Run the cases in a.workers processes; on GPUs, case j goes to GPU j mod (number of GPUs)."""
    if a.skip_existing:
        cases = [c for c in cases if not os.path.exists(os.path.join(outdir, f"k{c[0]:02d}_w{c[1]:02d}.json"))]
    devs = devices(a.device)
    jobs = [(c, outdir, a, devs[j % len(devs)]) for j, c in enumerate(cases)]
    if a.workers <= 1 or len(jobs) <= 1:
        res = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(min(a.workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(_job, jobs))
    return [r for r in res if r is not None]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", type=int, default=None, help="one array task: k = 20 - GROUP (20 windows)")
    ap.add_argument("--cases", nargs="+", default=None, help="k:window ... (local runs)")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--truth", default=TRUTH)
    ap.add_argument("--max-rounds", type=int, default=1500, dest="max_rounds")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--a-dtype", default="float32", choices=("float32", "float64"), dest="a_dtype",
                    help="precision of the SGD steps on A (B, the objective and the cores' master copy are float64)")
    ap.add_argument("--time-budget", type=float, default=None, dest="time_budget",
                    help="seconds for the whole run: no case starts in the last 30 min, training stops 10 min "
                         "before the end")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads per case (without --device)")
    ap.add_argument("--workers", type=int, default=2, help="cases in parallel")
    ap.add_argument("--device", default=None, help="cuda (all visible GPUs), cuda:0, mps or cpu")
    ap.add_argument("--skip-existing", action="store_true", dest="skip_existing")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.device == "cpu":
        a.device = None
    a.end = time.time() + a.time_budget if a.time_budget else None
    if a.check:
        sys.exit(0 if check(load_truth(a.truth), devices(a.device)[0] if a.device else None) else 1)
    outdir = os.path.abspath(a.outdir or os.path.join(RESULTS, "local_results_linear_bond"))
    if a.status:
        status(outdir)
        return
    fix_config(outdir, variant(a))
    _avoid_isolated()
    if a.group is not None:
        cases = [(K_GRID[-1] - a.group, w) for w in range(N_WIN)]
    else:
        cases = [tuple(int(x) for x in c.split(":")) for c in (a.cases or ["1:0", "6:0"])]
    print(f"{len(cases)} case(s), {a.workers} worker(s), device {a.device or 'cpu'}, outdir {outdir}", flush=True)
    res = run_cases(cases, outdir, a)
    if res:
        report(res)


if __name__ == "__main__":
    main()
