#!/usr/bin/env python3
"""
Lorenz 63: TN-NG-RC (src/tnngrc_model.py, started at NG-RC of src/ngrc_model.py)
against NG-RC over the sweep of the sampling interval: dt = linspace(0.001, 0.1, 20) (idt 0-19, the NG-RC
article's grid) and its extension linspace(0.1, 0.2, 20)[1:] (idt 20-38), x 20 windows each.

Per case (dt, window):
  0. Truth: solve_ivp's RK45 at its default tolerance from Y0, as in the NG-RC article, sampled
     every dt (--truth tight: DOP853 at rtol = atol = 1e-12).
  1. NG-RC: the window holds x_t, x_{t-dt}, x_{t-2dt} of x, y and z (L = 3 points per variable,
     9 entries).  Quadratic library (constant + 9 + 45 = 55 columns), each column standardised on
     the training data; ridge beta by walk-forward validation (fits of the training length ending
     10, 20 and 30 t.u. before the end of training, each scored by a 10 t.u. free run; grid
     1e-14 ... 1 and a quarter-decade refinement; ranked by the mean validation VPT at theta = 0.4,
     then by the NRMSE area, then by the larger beta); W_out = the ridge solution.
  2. TN-NG-RC at NG-RC: local map (1, z, z^2) on the z-scored entries, chi = d + 2 = 11, the cores
     of the pdf construction, B = M W^T: TN-NG-RC equals NG-RC (checked: features, increments,
     free run).
  3. Training at NG-RC's lambda (tnngrc_model.train_alternating): rounds of {100 SGD steps on the
     cores with B fixed, B = the exact ridge solution}; a round that raises the objective is
     undone; stop when it improves by less than --tol over --patience rounds, after --max-rounds
     (1500), or at the time budget.
  4. Free runs of 40 t.u. from the last training input; VPT = the time until the NRMSE (RMS error
     over x, y, z / the truth's RMS standard deviation) first exceeds theta, theta = 0.2, 0.4, 0.6,
     0.8, for NG-RC, the TN at the start and the trained TN (also at saved rounds).

Window w trains on [30 + 10 w, 60 + 10 w] t.u.  Above dt = 0.117 a window has fewer than 256 training pairs,
and every SGD step uses all of them.

Output: <outdir>/dtXX_wYY.json (scores, settings, convergence) and .npz (test truth and free runs as
float32, trained A and B, A0, B0, M, the readout matrices, the training history).
<outdir>/config.json fixes the variant.  A group (one array task on the cluster) is one dt with
its 20 windows: --group idt.

    python run_linear_bond.py --check
    python run_linear_bond.py --cases 5:3 12:8 19:13                  # idt:window, locally
    python run_linear_bond.py --groups 20-38 --workers 18 --device mps --gpu-workers 8 \
        --outdir ../L63-data/cluster_results_tnngrc_0.1_to_0.2            # a laptop: 8 cases on its GPU, 10 on CPUs
    (the whole sweep on a SLURM cluster: job.sh)
    python run_linear_bond.py --group 16 --workers 10 --device cuda --outdir ../L63-data/cluster_results_tnngrc_0.0_to_0.1
    python run_linear_bond.py --status --outdir ../L63-data/cluster_results_tnngrc_0.0_to_0.1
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
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, "src")))

import torch                                                          # noqa: E402
import ngrc_model as ngrc                                             # noqa: E402  NG-RC (src)
import tnngrc_model as tnn                                            # noqa: E402  TN-NG-RC from NG-RC (src)

# ============================= system and protocol =============================
SIGMA, BETA_L63, RHO = 10.0, 8.0 / 3.0, 28.0
Y0 = np.array([17.67715816276679, 12.931379185960404, 43.91404334248268])
N, L = 3, 3                     # variables; points per variable in the window (k = 2 delays)
VPT_THR = 0.4                   # NRMSE threshold of the VPT (validation, default)
THRS = (0.2, 0.4, 0.6, 0.8)
TRAIN_START0, TRAIN_WIDTH, WIN_STEP = 30.0, 30.0, 10.0     # window w trains on [30 + 10 w, 60 + 10 w]
TESTTIME, TAIL_BUF = 40.0, 5.0  # free run and the margin integrated after it, t.u.
DT_MIN, DT_MAX, N_DT, N_WIN = 0.001, 0.1, 20, 20
DT_EXT_MAX = 0.2                # the extension of the grid: linspace(0.1, 0.2, 20)[1:], idt 20 ... 38
TIGHT_TOL = 1e-12               # --truth tight: DOP853 rtol = atol
BETA_GRID = [10.0 ** e for e in range(-14, 1)]      # relative ridge: 1e-14 ... 1
REFINE_HALFWIDTH, REFINE_STEP = 0.5, 0.25           # +-0.5 decade in quarter decades
VAL_TU, VAL_BLOCKS = 10.0, 3    # walk-forward blocks: length (t.u.) and number
NRMSE_CAP = 10.0                # cap of the tie-breaking error area
SGD = dict(sgd_steps=100, lr0=1e-5, momentum=0.9, clip=1.0, batch_size=256)
SNAP_ROUNDS = (10, 25, 50, 100, 200, 500, 1000, 1500)
RESULTS = os.path.join(HERE, os.pardir, "L63-data")                 # local runs go here


def lorenz63_rhs(t, y):
    x, yv, z = y
    return [SIGMA * (yv - x), x * (RHO - z) - yv, x * yv - BETA_L63 * z]


def dt_grid():
    """idt 0-19: linspace(0.001, 0.1, 20), the NG-RC article's grid; idt 20-38: linspace(0.1, 0.2, 20)[1:],
    the same windows and protocol at coarser sampling."""
    return np.concatenate([np.linspace(DT_MIN, DT_MAX, N_DT), np.linspace(DT_MAX, DT_EXT_MAX, N_DT)[1:]])


def truth_solution(t_max, dt, truth="rk45"):
    """The sampled ground truth on np.arange(0, t_max, dt): 'rk45' = solve_ivp's RK45 at its
    default tolerance, 'tight' = DOP853 at TIGHT_TOL."""
    kw = dict(method="RK45") if truth == "rk45" else dict(method="DOP853", rtol=TIGHT_TOL, atol=TIGHT_TOL)
    return solve_ivp(lorenz63_rhs, (0.0, t_max), Y0, t_eval=np.arange(0.0, t_max, dt), **kw)


def val_blocks(tsp, trp, n_val, n_blocks):
    """Walk-forward (fit_start, fit_end) pairs, newest first: every fit holds exactly trp pairs
    and the block scored after it lies inside the training window; blocks are dropped when the
    history runs out."""
    out = []
    for j in range(1, n_blocks + 1):
        fs = tsp - j * n_val
        if fs - L < 0:
            break
        out.append((fs, fs + trp))
    return out


def case_plan(idt, w):
    """Sampling, windows and walk-forward fits of case (idt, w)."""
    dt = float(dt_grid()[idt])
    train_start = TRAIN_START0 + WIN_STEP * w
    train_end = train_start + TRAIN_WIDTH
    tsp, tep = int(train_start / dt), int(train_end / dt)
    n_val = max(8, int(round(VAL_TU / dt)))
    return dict(idt=idt, w=w, dt=dt, name=f"dt{idt:02d}_w{w:02d}", L=L,
                train_start=train_start, train_end=train_end, t_max=train_end + TESTTIME + TAIL_BUF,
                tsp=tsp, tep=tep, trp=tep - tsp, ttp=int(TESTTIME / dt), n_val=n_val,
                fits=val_blocks(tsp, tep - tsp, n_val, VAL_BLOCKS))


def valid_prediction_time(truth, pred, dt, thr=VPT_THR):
    """VPT = the time until the NRMSE first exceeds ``thr`` (0 if it does at t = 0, the whole run
    if never), and the NRMSE curve."""
    with np.errstate(all="ignore"):
        norm = np.sqrt((truth.std(axis=1) ** 2).mean())
        nrmse = np.sqrt(((truth - pred) ** 2).mean(axis=0)) / norm
    if not np.isfinite(nrmse[0]) or nrmse[0] > thr:
        return 0.0, nrmse
    if not np.any(nrmse > thr):
        return len(nrmse) * dt, nrmse
    return int(np.argmax(nrmse > thr)) * dt, nrmse


def vpts(truth, pred, dt):
    return {thr: float(valid_prediction_time(truth, pred, dt, thr)[0]) for thr in THRS}


def _argbest(trace):
    """Highest mean validation VPT, then the smallest error area, then the larger beta."""
    prim = np.array([t["vpt"] for t in trace])
    area = np.array([t["area"] for t in trace])
    logb = np.log10([t["beta"] for t in trace])
    return int(np.lexsort((-logb, area, -prim))[0])


def select_beta(blocks, dt):
    """Walk-forward ridge of NG-RC from (rollout, truth) blocks: BETA_GRID, then a quarter-decade
    refinement around the winner."""
    seen = {}

    def score(b):
        b = float(b)
        if b not in seen:
            v, areas = [], []
            for roll, truth in blocks:
                vpt, nr = valid_prediction_time(truth, roll(b), dt)
                v.append(float(vpt))
                areas.append(float(np.mean(np.clip(np.nan_to_num(
                    nr, nan=NRMSE_CAP, posinf=NRMSE_CAP, neginf=NRMSE_CAP), 0.0, NRMSE_CAP))))
            seen[b] = dict(beta=b, vpt=float(np.mean(v)), area=float(np.mean(areas)), vpt_blocks=v)

    for b in BETA_GRID:
        score(b)
    lo, hi = np.log10(min(BETA_GRID)), np.log10(max(BETA_GRID))
    trace = list(seen.values())
    c = np.log10(trace[_argbest(trace)]["beta"])
    n = int(round(REFINE_HALFWIDTH / REFINE_STEP))
    for j in range(-n, n + 1):
        e = c + j * REFINE_STEP
        if lo - 1e-9 <= e <= hi + 1e-9:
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
    """Write through a temporary file in the same folder, then rename: a case file is either
    complete or absent."""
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
    for _ in range(50):                          # another task may still be writing it
        try:
            with open(path) as fh:
                old = json.load(fh)
            break
        except ValueError:
            time.sleep(0.2)
    if json.loads(json.dumps(cfg)) != old:
        sys.exit(f"{path} holds another variant:\n  {old}\nthis run:\n  {cfg}\nuse another --outdir")


def variant(a):
    """Everything that defines the results of a run (written to config.json)."""
    return dict(method="tnngrc_exact_ngrc_start", system="lorenz63", k=L - 1, local_map="(1, z, z^2)",
                chi=N * L + 2, ngrc="quadratic, 55 features, standardised", truth=a.truth,
                max_rounds=a.max_rounds, tol=a.tol, patience=a.patience, a_dtype=a.a_dtype, **SGD)


def _avoid_isolated():
    """Move this process (and the workers it starts) onto the CPUs of its allocation that the
    kernel load-balances: some cluster nodes isolate CPUs, and a worker started on one never leaves
    it."""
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
def run_case(idt, w, outdir, a, device=None, deadline=None, quiet=False):
    t0 = time.time()
    p = case_plan(idt, w)
    dt, tsp, tep, ttp, n_val = p["dt"], p["tsp"], p["tep"], p["ttp"], p["n_val"]
    Y = truth_solution(p["t_max"], dt, a.truth).y.T                   # (T, 3)
    X, _ = ngrc.delay_embedding(Y, N, L)
    truth = Y[tep - 1: tep - 1 + ttp].T

    # 1. NG-RC (quadratic library), walk-forward ridge
    sel = select_beta([(ngrc.ngrc_path(X, N, L, fs, fe, n_val), Y[fe - 1: fe - 1 + n_val].T)
                       for fs, fe in p["fits"]], dt)
    beta = sel["beta"]
    ng = ngrc.ngrc_path(X, N, L, tsp, tep, ttp)
    pred_ng = ng(beta)
    W, lam = ng.last_W, beta * ng.norm

    # 2. TN-NG-RC at NG-RC: the pdf cores, B = M W^T at the masked entries
    prep = tnn.prepare(Y, N, L, tsp, tep - tsp)
    model = tnn.Model(prep, ng)
    A0, B0 = tnn.pdf_cores(model.d), W.T.copy()
    F0 = model.features(A0, prep["P"])
    pred_t0 = model.rollout(A0, B0, ttp)
    check = dict(feat=float(np.abs(F0 - ng.F[None]).max()),
                 incr=float(np.abs(model.predict(F0, B0) - ng.F @ W.T).max()),
                 run_5tu=_run_diff(pred_t0, pred_ng, int(5 / dt)),
                 **tnn.ridge_check(model, A0, B0, lam, device))

    # 3. training: SGD on A, exact B, until convergence
    t1 = time.time()
    tr = tnn.train_alternating(model, A0, B0, lam, **SGD, max_rounds=a.max_rounds, tol=a.tol,
                               patience=a.patience, snap_rounds=SNAP_ROUNDS,
                               log_every=0 if quiet else 100, tag=p["name"], deadline=deadline,
                               dtype=getattr(torch, a.a_dtype), n_par=a.threads, device=device)
    t_train = time.time() - t1

    # 4. free runs and scores
    pred_tn = model.rollout(tr["A"], tr["B"], ttp)
    best = np.minimum.accumulate(tr["hist"][:, 3]) / tr["J0"]
    ck = {str(s): dict(vpt=vpts(truth, model.rollout(A, B, ttp), dt), J=float(best[s]),
                       train_mse=tnn.mse(model, A, B))
          for s, (A, B) in sorted(tr["snaps"].items())}
    out = dict(name=p["name"], idt=idt, window=w, dt=dt, train_start=p["train_start"],
               train_end=p["train_end"], chi=model.chi, n_features=int(ng.F.shape[1]),
               n_params_A=int(A0.size), beta=beta, lam=lam, beta_at_edge=sel["at_edge"],
               vpt_val=sel["vpt_val"], check=check, J0=tr["J0"], J=tr["J"], rounds=tr["rounds"],
               why=tr["why"], converged=tr["converged"], n_rejected=int((tr["hist"][1:, 2] == 0).sum()),
               train_mse0=tnn.mse(model, A0, B0), train_mse=tnn.mse(model, tr["A"], tr["B"]),
               dA=float(np.linalg.norm(tr["A"] - A0) / np.linalg.norm(A0)),
               vpt_ngrc=vpts(truth, pred_ng, dt), vpt_tn0=vpts(truth, pred_t0, dt),
               vpt_tn=vpts(truth, pred_tn, dt), checkpoints=ck, sec_parts=tr["sec"],
               sec_train=round(t_train, 1), sec=round(time.time() - t0, 1), host=os.uname()[1],
               device=str(device or "cpu"))

    def f32(x):                                # a blown-up free run becomes inf: fine
        with np.errstate(over="ignore", invalid="ignore"):
            return np.asarray(x, dtype=np.float32)
    _atomic(os.path.join(outdir, p["name"] + ".npz"), lambda fh: np.savez(
        fh, truth=f32(truth), pred_ngrc=f32(pred_ng), pred_tn0=f32(pred_t0), pred_tn=f32(pred_tn),
        hist=tr["hist"], A=tr["A"], B=tr["B"], A0=A0, B0=B0, M=model.M,
        readout_matrices=model.readout_matrices(tr["B"]), x_mu=prep["x_mu"], x_sd=prep["x_sd"],
        dt=dt, beta=beta, lam=lam), mode="wb")
    _atomic(os.path.join(outdir, p["name"] + ".json"),        # last: marks the case done
            lambda fh: json.dump(out, fh, indent=1, default=float))
    return out


# ============================= the stored models, for the notebook ==============
def window_from(run, n):
    """Variable-major windows (w, 9) at step n of stored runs (w, 3, T): x_n, x_{n-1}, x_{n-2}."""
    return np.stack([run[:, :, n - dl] for dl in range(L)], 2).reshape(run.shape[0], -1)


def case_map(cases, which="tn"):
    """Batched one-step map of the TN-NG-RC of stored case files: which = 'tn' (trained A, B) or
    'ngrc' (the start A0, B0: NG-RC to round-off).  Windows (w, 9, n) -> (w, 9, n)."""
    ka, kb = ("A", "B") if which == "tn" else ("A0", "B0")
    A = np.stack([d[ka] for d in cases])                           # (w, 9, 3, chi, chi)
    B = np.stack([d[kb] for d in cases])                           # (w, 55, 3)
    M = np.stack([d["M"] for d in cases])                          # (w, 55, 55)
    xmu = np.stack([d["x_mu"] for d in cases])                     # (w, 9)
    xsd = np.stack([d["x_sd"] for d in cases])
    chi, d_sites = A.shape[-1], A.shape[1]
    masks = [tnn.mask_positions(o, d_sites) for o in tnn.cut_orders(N, L)]
    orders = tnn.cut_orders(N, L)
    heads = np.arange(N) * L
    eye = np.eye(chi)

    def step(Xw):
        Z = (Xw - xmu[:, :, None]) / xsd[:, :, None]               # (w, 9, n)
        P = Z[..., None] ** np.arange(3)                           # (w, 9, n, 3)
        C = np.einsum("wsna,wsabc->wnsbc", P, A)                   # (w, n, 9, chi, chi)
        D = np.empty((Xw.shape[0], Xw.shape[2], N))
        for i, (order, (r, c)) in enumerate(zip(orders, masks)):
            E = np.broadcast_to(eye, C.shape[:2] + (chi, chi))
            for s in order:
                E = E @ C[:, :, s]
            F = np.einsum("wnk,wkf->wnf", E[:, :, r, c], M)       # (w, n, 55)
            D[:, :, i] = np.einsum("wnf,wf->wn", F, B[:, :, i])
        new = Xw.copy()
        for dl in range(L - 1, 0, -1):
            new[:, heads + dl] = Xw[:, heads + dl - 1]
        new[:, heads] = Xw[:, heads] + D.transpose(0, 2, 1)
        return new

    return step


def case_maps(idt, results_dir, wins=range(N_WIN)):
    """The one-step maps of NG-RC and of the trained TN-NG-RC of every window of one dt, from the
    stored case files alone (the truth is not integrated again: the cluster's RK45 trajectory is not
    reproducible on another machine).  The runs start from the stored truth at the start of the
    test free run.  Check: from step 2 on, a stored free run holds its own whole window, and every
    next point must be the map's (to float32)."""
    cases = [np.load(os.path.join(results_dir, f"dt{idt:02d}_w{w:02d}.npz")) for w in wins]
    truth = np.stack([d["truth"].astype(float) for d in cases])    # (w, 3, T)
    x0 = window_from(truth, 2)
    out = dict(windows=list(wins), cases=cases, ng=(case_map(cases, "ngrc"), x0),
               tn=(case_map(cases, "tn"), x0))
    for tag, key in (("ng", "pred_ngrc"), ("tn", "pred_tn")):
        run = np.stack([d[key].astype(float) for d in cases])      # (w, 3, T)
        step = out[tag][0]
        for n in range(2, 62):
            with np.errstate(all="ignore"):
                nxt = step(window_from(run, n)[:, :, None])[:, ::L, 0]
            ref = run[:, :, n + 1]
            ok = np.isfinite(ref).all(1) & (np.abs(ref) < 100).all(1)
            err = np.max(np.abs(nxt[ok] - ref[ok]) / (1 + np.abs(ref[ok]))) if ok.any() else 0.0
            assert err < 1e-4, f"{tag} dt{idt:02d}: map differs from the stored run at step {n} ({err:.1e})"
    return out


# ============================= self-test =====================================
def check(device=None):
    """The model's self-test, then on the case dt = 0.1, window 0: the start equals NG-RC and two
    training rounds lower the objective (on ``device`` too, if given)."""
    ok = tnn.selftest(device=device)
    t0 = time.time()
    p = case_plan(N_DT - 1, 0)
    Y = truth_solution(p["t_max"], p["dt"]).y.T
    X, _ = ngrc.delay_embedding(Y, N, L)
    ng = ngrc.ngrc_path(X, N, L, p["tsp"], p["tep"], 200)
    pred_ng = ng(1e-4)
    prep = tnn.prepare(Y, N, L, p["tsp"], p["trp"])
    model = tnn.Model(prep, ng)
    A0, B0 = tnn.pdf_cores(model.d), ng.last_W.T.copy()
    F0 = model.features(A0, prep["P"])
    errs = dict(features=np.abs(F0 - ng.F[None]).max(),
                trace_readout=np.abs(np.einsum("ibc,incb->ni", model.readout_matrices(B0),
                                               model.environments(A0, prep["P"])) - ng.F @ B0).max(),
                free_run_1tu=_run_diff(model.rollout(A0, B0, 200), pred_ng, int(1 / p["dt"])))
    tr = tnn.train_alternating(model, A0, B0, 1e-4 * ng.norm, max_rounds=2, device=device, **SGD)
    print(f"  case {p['name']}: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items())
          + f"; 2 rounds J/J0 {tr['J'] / tr['J0']:.3f}; {time.time() - t0:.1f} s")
    ok &= (errs["features"] < 1e-12 and errs["trace_readout"] < 1e-10 and errs["free_run_1tu"] < 1e-6
           and tr["J"] < tr["J0"])
    print("check passed" if ok else "CHECK FAILED")
    return ok


# ============================= driver ========================================
def status(outdir, idts):
    """Cases done of the dt indices ``idts``, and those with missing cases: the --array list."""
    done = {(i, w) for i in idts for w in range(N_WIN)
            if os.path.exists(os.path.join(outdir, f"dt{i:02d}_w{w:02d}.json"))}
    groups = [i for i in idts if any((i, w) not in done for w in range(N_WIN))]
    print(f"{len(done)}/{len(idts) * N_WIN} cases done in {outdir}")
    print("groups with missing cases (--array):", ",".join(map(str, groups)) or "none")


def report(res):
    print(f"\n{'case':10}{'dt':>8}{'beta':>9} | VPT θ=0.4: {'NG-RC':>7}{'TN start':>9}{'TN trained':>11} |"
          f" {'J/J0':>6}{'rounds':>7} stop   check(feat, incr, run5)   time")
    for r in res:
        f = lambda d: d.get(0.4, d.get("0.4", np.nan))
        print(f"{r['name']:10}{r['dt']:8.4f}{r['beta']:9.1e} | {'':11}{f(r['vpt_ngrc']):7.2f}"
              f"{f(r['vpt_tn0']):9.2f}{f(r['vpt_tn']):11.2f} | {r['J'] / r['J0']:6.3f}{r['rounds']:7d}"
              f" {r['why']:6} {r['check']['feat']:.0e} {r['check']['incr']:.0e} "
              f"{r['check']['run_5tu']:.0e}   {r['sec']:.0f} s")


def _job(job):
    (idt, w), outdir, a, device = job
    torch.set_num_threads(1 if device else a.threads)
    if a.end is not None and time.time() > a.end - 1800:      # too late to start a case
        return None
    deadline = None if a.end is None else a.end - 600
    return run_case(idt, w, outdir, a, device=device, deadline=deadline, quiet=a.workers > 1)


def devices(device):
    """'cuda' -> every visible GPU (cuda:0, cuda:1, ...); otherwise [device]."""
    if device == "cuda":
        return [f"cuda:{g}" for g in range(max(1, torch.cuda.device_count()))]
    return [device]


def run_cases(cases, outdir, a):
    """Run the cases in a.workers processes; on GPUs, case j goes to GPU j mod (number of GPUs).  With
    a.gpu_workers, that many of the running cases use the device and the others the CPU (one thread each)."""
    if a.skip_existing:
        cases = [c for c in cases if not os.path.exists(os.path.join(outdir, f"dt{c[0]:02d}_w{c[1]:02d}.json"))]
    devs = devices(a.device)
    if a.device and a.gpu_workers and a.gpu_workers < a.workers:
        devs = devs * a.gpu_workers + [None] * (a.workers - a.gpu_workers)
    jobs = [(c, outdir, a, devs[j % len(devs)]) for j, c in enumerate(cases)]
    if a.workers <= 1 or len(jobs) <= 1:
        res = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(min(a.workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(_job, jobs))
    return [r for r in res if r is not None]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", type=int, default=None, help="one array task: the dt index idt (20 windows)")
    ap.add_argument("--groups", default=None, help="dt indices a-b (all their windows; also the range of --status, "
                                                   "default 0-19)")
    ap.add_argument("--cases", nargs="+", default=None, help="idt:window ... (local runs)")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--truth", default="rk45", choices=("rk45", "tight"))
    ap.add_argument("--max-rounds", type=int, default=1500, dest="max_rounds")
    ap.add_argument("--tol", type=float, default=1e-3, help="relative improvement over --patience rounds")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--a-dtype", default="float32", choices=("float32", "float64"), dest="a_dtype",
                    help="precision of the SGD steps on A (B, the objective and the cores' master copy are float64)")
    ap.add_argument("--time-budget", type=float, default=None, dest="time_budget",
                    help="seconds for the whole run: no case starts in the last 30 min, training stops 10 min "
                         "before the end")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per case (without --device)")
    ap.add_argument("--workers", type=int, default=3, help="cases in parallel")
    ap.add_argument("--device", default=None, help="cuda (all visible GPUs), cuda:0, mps or cpu")
    ap.add_argument("--gpu-workers", type=int, default=0, dest="gpu_workers",
                    help="with --device: only this many of the --workers cases on the device, the others on the CPU")
    ap.add_argument("--skip-existing", action="store_true", dest="skip_existing")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.device == "cpu":
        a.device = None
    a.end = time.time() + a.time_budget if a.time_budget else None
    if a.check:
        sys.exit(0 if check(devices(a.device)[0] if a.device else None) else 1)
    outdir = os.path.abspath(a.outdir or os.path.join(RESULTS, "local_results_linear_bond"))
    lo, hi = map(int, (a.groups or "0-19").split("-"))
    if a.status:
        status(outdir, list(range(lo, hi + 1)))
        return
    fix_config(outdir, variant(a))
    _avoid_isolated()
    if a.group is not None:
        cases = [(a.group, w) for w in range(N_WIN)]
    elif a.groups:
        cases = [(i, w) for i in range(lo, hi + 1) for w in range(N_WIN)]
    else:
        cases = [tuple(int(x) for x in c.split(":")) for c in (a.cases or ["5:3", "12:8", "19:13"])]
    print(f"{len(cases)} case(s), {a.workers} worker(s), device {a.device or 'cpu'}, outdir {outdir}", flush=True)
    res = run_cases(cases, outdir, a)
    if res:
        report(res)


if __name__ == "__main__":
    main()
