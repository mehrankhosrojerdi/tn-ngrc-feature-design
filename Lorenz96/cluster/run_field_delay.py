#!/usr/bin/env python3
"""
Lorenz 96 (F = 8): NG-RC against TN-NG-RC from a local start, on the velocity target with delays.

Data.  The trajectory: RK45 (rtol = atol = 1e-12) from x0 = F + 0.01 e_0, sampled at dt = 0.01, the first 60 t.u.
discarded.  Window w ends at sample e_w, where the test free run starts (t = 0).  The held-out block is the last
10 t.u. before e_w; the S training states lie before it, one every fifth sample.  Every model reads the current
state and k delayed states,

    u(t) = (x(t), x(t - tau), ..., x(t - k tau)),   k = 2, tau = DELAY_PTS samples (25: tau = 0.25),

and returns the velocity f = dx/dt at t, whose target is the nine-point (eighth-order) central difference.

Models (src), per case (N variables, S training states, window w), the same states for all:
  A  NG-RC (ngrc_model.Library, or ngrc_model.KLib, its dual kernel form for S < p): the constant, the D = N (k + 1)
     entries of the standardised u and their D (D + 1) / 2 products, every column standardised; ridge by
     walk-forward free-run validation on three blocks of 10 t.u. (threshold THR_SEL).
  C  uniform TN-NG-RC ring (tnngrc_local_model.DRing): one site per (variable, delay), one core per delay slot
     shared by all variables, one readout, local map (1, z), chi = 8: (k + 1) 2 chi^2 + chi^2 = 448 parameters at
     every N.  Local start, then geodesic Levenberg-Marquardt (tnngrc_local_model.lm, N_ITER iterations);
     of the checkpoints the one with the longest free run on the held-out block is kept.
  B  non-uniform TN-NG-RC ring (tnngrc_local_model.NURing): every site its own core, every output its own readout,
     N (k + 1) 2 chi^2 + N chi^2 parameters; trained as C.
  base: the chaos-limited reference, the truth from x(e_w) perturbed by 1e-6 (relative).
Every free run integrates the learned delay differential equation by RK45 (dde_run: Dormand-Prince 5(4),
rtol = atol = 1e-12, each trajectory with its own step, the past kept at Chebyshev-Lobatto nodes) from the true
past, over 20 t.u.  VPT = the first time the RMS error over the variables exceeds theta x the RMS of the test truth,
theta = 0.2, 0.4, 0.6, 0.8.

Grids (environment; each grid writes its own results folder, whose config.json fixes the protocol):
  (default)                    N = 6, 8, ..., 32, 64, 128, 256, 512 x 20 windows, S = 1000: A, C and base
  L96_DELAY_GRID=adjacent      the same protocol with the training states ending at the free-run start (the
                               held-out block and the walk-forward blocks before them): N = 6, 14, 512, windows 2-11
  L96_DELAY_GRID=samples       N = 8, 16, 32 x S = round(linspace(100, 1500, 100)): A, C and base, the windows
                               placed for the largest S (the same test windows at every S)
  L96_DELAY_GRID=samples_low   N = 8, 16 x S = 10 ... 99, the samples grid's windows: A, C
  L96_DELAY_GRID=samples_nu    N = 8, 16 x S = 10 ... 99 and the samples grid's S, its windows: B
  L96_DELAY_GRID=thresholds    the training-size edge of each model (L96_THR_PART small or large; S around the
                               predicted edge, L96_THR_F_C other factors, L96_THR_ONLY some points)
  L96_DELAY_GRID=fixedS        N x windows at a fixed S (L96_FIX_S = 100), the samples grid's windows (L96_FIX_N,
                               L96_FIX_MODELS, L96_FIX_WINDOWS, L96_FIX_B_MAX_N)
  L96_MODELS                   only these models; L96_INIT_READOUT=rand: the rings start from a random readout
                               (no closed-form fit); L96_WINDOWS: only these windows (the geometry keeps all)
The grids of the article's data and their results folders are in job.sh.

Output: <outdir>/<case>.json (scores, settings) and .npz (free runs, error curves, LM histories, parameters);
<outdir>/truth/N<NNNN>.npy the trajectories; <outdir>/config.json fixes the protocol.

    python run_field_delay.py --check
    python run_field_delay.py --cases N0010_S1000_k2_w00 --outdir ../L96-data/local_results
    python run_field_delay.py --status --ntasks 8 --outdir ../L96-data/cluster_results_main
    python run_field_delay.py --task 0 --ntasks 8 --workers 4 --device cuda --skip-existing --outdir ...
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
import glob
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
from scipy.integrate import RK45, solve_ivp
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, "src")))
import ngrc_model as ngrc                       # noqa: E402  NG-RC: Library, KLib (src)
import tnngrc_local_model as tnl                # noqa: E402  TN-NG-RC from a local start: tnl.DRing, tnl.NURing, lm (src)

RESULTS = os.path.join(HERE, os.pardir, "L96-data")

# ============================= system and protocol =============================
F_FORCE = 8.0
DT = 0.01
RK_TOL = 1e-12                  # RK45 rtol = atol, of the truth and of every free run
X_BIG = 1e4                     # a free run past |x| = X_BIG (~ 1000 x the attractor) has blown up
H_MIN = 1e-8                    # ... and so has one whose RK45 step falls below H_MIN
TRANSIENT_PTS = 6000            # 60 t.u. discarded
STRIDE = 5                      # one training state every fifth sample
HALO = 4                        # the nine-point stencil reaches four samples each side
HELD_PTS = 1000                 # 10 t.u. held-out block (ridge of NG-RC, checkpoint of the rings)
TEST_PTS = 2000                 # 20 t.u. free run
SPACING_PTS = 2500              # 25 t.u. between the test starts of consecutive windows
THRS = (0.2, 0.4, 0.6, 0.8)
THR_SEL = 0.4                   # threshold of the model selection (ridge of A, checkpoint of B, C)
VAL_BLOCKS = 3                  # walk-forward blocks of A
BETA_GRID = [10.0 ** e for e in range(-16, 1)]      # relative ridge of A: 1e-16 ... 1
REFINE_HALFWIDTH, REFINE_STEP = 0.5, 0.25           # then +-0.5 decade in quarter decades
NRMSE_CAP = 10.0
PERTURB = 1e-6                  # relative perturbation of the chaos-limited reference
CHI = 8
N_ITER = 1000                   # LM iterations
FD_COEF = (4 / 5, -1 / 5, 4 / 105, -1 / 280)       # eighth-order (nine-point) central first derivative
K_DELAY = int(os.environ.get("L96_DELAYS", "2"))  # k delayed states (k = 2: three points per variable)
LPTS = K_DELAY + 1
DELAY_PTS = int(os.environ.get("L96_DELAY_PTS", "25"))   # tau = DELAY_PTS samples (25: 0.25 t.u.)
S_TRAIN = 1000
N_LIST = tuple(range(6, 33, 2)) + (64, 128, 256, 512)
NWIN = int(os.environ.get("L96_NWIN", "20"))
GEOM = os.environ.get("L96_DELAY_GRID", "")     # adjacent: training states end at the free-run start (figures)
ADJ = GEOM == "adjacent"
if ADJ:
    N_LIST, WINS = (6, 14, 512), tuple(range(2, 12))   # windows 0, 1: the validation blocks would reach the transient
elif GEOM == "samples":
    N_LIST, WINS = (8, 16, 32), tuple(range(NWIN))
elif GEOM in ("samples_low", "samples_nu"):      # samples_low: the small-S end of the samples grid, same windows;
    N_LIST, WINS = (8, 16), tuple(range(NWIN))   # samples_nu: the non-uniform ring over both S ranges, same windows
elif GEOM == "fixedS":                            # VPT against N at a fixed training set (S = FIX_S), all three models
    N_LIST = tuple(int(n) for n in os.environ.get("L96_FIX_N", "4,5,6,7,8,10,12,16,20,24,32,48,64").split(","))
    WINS = tuple(range(NWIN))
elif GEOM == "thresholds":                        # the training-size edge of each model (THR_POINTS), L96_THR_PART:
    THR_PART = os.environ.get("L96_THR_PART", "small")   # small: N = 8, 16 (the samples grid's windows); large: 32, 64
    if THR_PART not in ("small", "large"):
        raise SystemExit(f"L96_THR_PART={THR_PART}: use small or large")
    N_LIST, WINS = ((8, 16) if THR_PART == "small" else (32, 64)), tuple(range(NWIN))
elif GEOM:
    raise SystemExit(f"L96_DELAY_GRID={GEOM}: use adjacent, samples, samples_low, samples_nu, thresholds or fixedS, or "
                     "leave it unset")
else:
    WINS = tuple(range(NWIN))
LOW = GEOM == "samples_low"
NU = GEOM == "samples_nu"
SAMPLES = GEOM == "samples" or LOW or NU
FIXS = GEOM == "fixedS"
FIX_S = int(os.environ.get("L96_FIX_S", "100"))    # fixedS: the training states of every case (same windows at any S)
FIX_B_MAX_N = int(os.environ.get("L96_FIX_B_MAX_N", "32"))   # fixedS: the non-uniform ring up to this N (448 N parameters)
LM_DUAL_MIN_P = 20000                             # LM of a ring with at least this many parameters and more parameters
                                                  # than residuals (S N): the dual step (tnl.lm)
MODELS = ("B",) if NU else ("A", "B", "C") if FIXS else ("A", "C")   # A NG-RC, B non-uniform ring, C shared-core ring
if FIXS and os.environ.get("L96_FIX_MODELS"):     # fixedS: a subset of the models (e.g. C), a new protocol: own --outdir
    MODELS = tuple(m for m in ("A", "B", "C") if m in os.environ["L96_FIX_MODELS"].split(","))
if os.environ.get("L96_MODELS"):                  # any grid: only these models (e.g. C), a new protocol: own --outdir
    MODELS = tuple(m for m in ("A", "B", "C") if m in os.environ["L96_MODELS"].split(","))
INIT_READOUT = os.environ.get("L96_INIT_READOUT", "ls")   # the rings' initial readout before LM: ls, the least-squares
if INIT_READOUT not in ("ls", "rand"):                    # fit to the start cores (all earlier runs), or rand, a small
    raise SystemExit(f"L96_INIT_READOUT={INIT_READOUT}: use ls or rand")   # random readout (no closed-form fit),
RAND_B_SD = 0.1                                   # N(0, RAND_B_SD^2) entries, seeded per case; a new protocol: own --outdir
_RW = os.environ.get("L96_WINDOWS", "")         # run only these windows (comma list); the geometry keeps NWIN windows
RUN_WINS = tuple(w for w in WINS if str(w) in _RW.split(",")) if _RW else WINS
if GEOM == "thresholds":                          # one window a case (L96_THR_WINDOWS, default 0; L96_WINDOWS ignored)
    RUN_WINS = tuple(int(w) for w in os.environ.get("L96_THR_WINDOWS", "0").split(","))
if GEOM == "fixedS":                              # two windows (L96_FIX_WINDOWS, default 0, 1; L96_WINDOWS ignored)
    RUN_WINS = tuple(int(w) for w in os.environ.get("L96_FIX_WINDOWS", "0,1").split(","))
S_HIGH = tuple(int(s) for s in np.round(np.linspace(100, 1500, 100)))
S_LIST = (tuple(range(10, 100)) if LOW else tuple(range(10, 100)) + S_HIGH if NU else S_HIGH if SAMPLES
          else (FIX_S,) if FIXS else (S_TRAIN,))
THR = GEOM == "thresholds"
THR_F_A = (0.9, 0.97, 1.0, 1.03, 1.1, 1.3)                         # S / p_f, NG-RC
THR_F_C = (0.5, 0.65, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0)      # S / (P / N), TN-NG-RC, P = (2 (k + 1) + 1) chi^2
if os.environ.get("L96_THR_F_C"):                 # other TN-NG-RC factors (e.g. below 0.5 where the edge lies lower):
    THR_F_C = tuple(float(f) for f in os.environ["L96_THR_F_C"].split(","))   # a new protocol, so its own --outdir
THR_POINTS = (((("C", 8, 16), ("C", 8, 24), ("C", 16, 16), ("C", 16, 24)) if THR_PART == "small" else
               (("A", 32, None), ("A", 64, None)) + tuple(("C", N, x) for N in (32, 64) for x in (8, 16, 24)))
              if THR else ())


def thr_S(model, N, chi):
    """The S of a thresholds point: factors around its predicted edge, S = p_f (NG-RC) or P / N (TN-NG-RC); the small
    part stays within S = 1500, so that its windows are those of the samples grid."""
    s0, fs = (ngrc.p_lib(N * LPTS), THR_F_A) if model == "A" else ((2 * LPTS + 1) * chi * chi / N, THR_F_C)
    cap = 1500 if THR_PART == "small" else 10 ** 9
    return tuple(sorted({min(cap, max(2, int(round(f * s0)))) for f in fs}))


if THR:
    S_LIST = tuple(sorted({S for pt in THR_POINTS for S in thr_S(*pt)}))
S_MAX = (max(S_HIGH) if SAMPLES else max(1500, max(S_LIST)) if THR and THR_PART == "large" else 1500 if THR or FIXS
         else max(S_LIST))                        # the windows leave room for the largest S of the grid (fixedS: the
                                                  # samples grid's windows)
TAIL_PTS = 300                                    # the training side of the figures: the last 3 t.u. of training states
Q_NODES = 8                                       # Chebyshev-Lobatto points per sample interval of the past
NOISE, NOISE_N = tnl.NOISE, tnl.NOISE_N
LAGS = tuple(j * DELAY_PTS for j in range(1, LPTS))   # the delays in sample intervals
KDP = K_DELAY * DELAY_PTS                         # the past a model reads, in samples
assert DELAY_PTS >= 1 and K_DELAY >= 0


def _t(x, dev):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64, device=dev)


# ============================= truth, derivatives, scores =====================
def l96(t, x):
    return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F_FORCE


def integrate(x0, n):
    """n samples at DT from x0 by RK45 (dense output at the sample times)."""
    sol = solve_ivp(l96, (0.0, (n - 1) * DT), np.asarray(x0, float), method="RK45", rtol=RK_TOL,
                    atol=RK_TOL, t_eval=np.arange(n) * DT)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T


def fd(Y, idx):
    """f at the samples idx by the nine-point central difference."""
    idx = np.asarray(idx)
    return sum(c * (Y[idx + k] - Y[idx - k]) for k, c in enumerate(FD_COEF, 1)) / DT


def fingerprint(Y):
    return hashlib.sha1(np.ascontiguousarray(Y).tobytes()).hexdigest()[:16]


def scores(pred, truth):
    """VPT at every theta, the NRMSE area and the RMS error curve of a free run (N, T)."""
    with np.errstate(all="ignore"):
        rmse = np.sqrt(np.mean((pred - truth) ** 2, axis=0))
        sig = float(np.sqrt(np.mean(truth ** 2)))
    vpt = {}
    for thr in THRS:
        bad = (~np.isfinite(rmse)) | (rmse > thr * sig)
        vpt[str(thr)] = float((int(np.argmax(bad)) if bad.any() else len(rmse)) * DT)
    nr = np.nan_to_num(rmse / sig, nan=NRMSE_CAP, posinf=NRMSE_CAP, neginf=NRMSE_CAP)
    return vpt, float(np.mean(np.clip(nr, 0.0, NRMSE_CAP))), rmse


def vpt_sel(pred, truth, thr=THR_SEL):
    """Selection score on the held-out block: VPT at thr and the NRMSE area."""
    with np.errstate(all="ignore"):
        rmse = np.sqrt(np.mean((pred - truth) ** 2, axis=0))
        sig = float(np.sqrt(np.mean(truth ** 2)))
    bad = (~np.isfinite(rmse)) | (rmse > thr * sig)
    nr = np.nan_to_num(rmse / sig, nan=NRMSE_CAP, posinf=NRMSE_CAP, neginf=NRMSE_CAP)
    return float((int(np.argmax(bad)) if bad.any() else len(rmse)) * DT), float(np.mean(np.clip(nr, 0, NRMSE_CAP)))


DP_A = ((), (1 / 5,), (3 / 40, 9 / 40), (44 / 45, -56 / 15, 32 / 9),
        (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
        (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656))       # Dormand-Prince 5(4)
DP_B = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84)
DP_E = (-71 / 57600, 0.0, 71 / 16695, -71 / 1920, 17253 / 339200, -22 / 525, 1 / 40)


def _seed(name, tag):
    return int(hashlib.sha1(f"{name}/{tag}".encode()).hexdigest()[:8], 16)


def _atomic(path, write, mode="w"):
    """Write through a temporary file in the same folder, then rename."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, mode) as fh:
        write(fh)
    os.replace(tmp, path)



# ============================= cases and windows ==============================
def p_lib(N):
    return ngrc.p_lib(N * LPTS)


def case_name(kind, N, w, S=S_TRAIN, model=None, chi=None):
    if model is not None:                         # thresholds grid: A_N0064_S18721_w00, C16_N0008_S00224_w00
        return f"{model}{chi or ''}_N{N:04d}_S{S:05d}_w{w:02d}"
    return f"N{N:04d}_base_w{w:02d}" if kind == "base" else f"N{N:04d}_S{S:04d}_k{K_DELAY}_w{w:02d}"


def cost(c):
    if c["kind"] == "base":
        return 1.0
    N, D = c["N"], c["N"] * LPTS
    if THR:                                       # NG-RC: the eigen-solve; ring: LM with its Jacobian, 1000 iterations
        if c["model"] == "A":
            p = p_lib(N)
            return 1e-12 * 4 * (p ** 3 + c["S"] * p * p)
        x = c["chi"]                              # per iteration ~ 73 N S chi^4 (Jacobian sweeps and J^T J)
        return 1e-12 * 1000 * 73 * N * c["S"] * x ** 4
    if NU:                                        # LM of the non-uniform ring: J^T J ~ N S P^2, P ~ N
        return N ** 3 * (c["S"] + 100) * 1e-6
    if FIXS:                                      # the non-uniform ring dominates up to FIX_B_MAX_N
        return (N ** 3 if N <= FIX_B_MAX_N and "B" in MODELS else 0) + 3e-6 * D * D + N
    return 1.0 + N * 1.0 + 3e-6 * D * D


@functools.lru_cache(maxsize=1)
def all_cases():
    if THR:                                       # L96_THR_ONLY: run only these points (comma list, e.g. C16_N32,A_N64)
        only = [t for t in os.environ.get("L96_THR_ONLY", "").split(",") if t]
        cs = [dict(kind="main", model=m, chi=x, N=N, w=w, S=S, name=case_name("main", N, w, S, m, x))
              for m, N, x in THR_POINTS if not only or f"{m}{x or ''}_N{N}" in only
              for S in thr_S(m, N, x) for w in RUN_WINS]
        return tuple(sorted(cs, key=lambda c: (-cost(c), c["name"])))
    cs = [dict(kind=kind, N=N, w=w, S=S, name=case_name(kind, N, w, S))
          for N in N_LIST for w in RUN_WINS for kind in (("main",) if ADJ or LOW or NU or FIXS else ("main", "base"))
          for S in (S_LIST if kind == "main" else (S_TRAIN,))]
    first = (lambda c: c["w"] >= NWIN // 2) if SAMPLES else (lambda c: False)   # samples: the first half of the windows first
    return tuple(sorted(cs, key=lambda c: (first(c), -cost(c), c["name"])))


FIX_ALONE_N = tuple(int(n) for n in os.environ.get("L96_FIX_ALONE_N", "").split(",") if n)   # fixedS: these N one
                                                  # case a task (a GPU of their own); scheduling only, not the protocol


def task_cases(cs, task, ntasks):
    """The cases of array task `task`: every ntasks-th case of the list; samples grid with an even ntasks: the first
    ntasks / 2 tasks share the windows w < NWIN / 2 and the others the rest, so the first half of the windows is done
    when the first round of tasks ends.  fixedS with FIX_ALONE_N: the cases of those N first, one a task, then the
    other cases every (ntasks - their number)-th over the remaining tasks."""
    if FIXS and FIX_ALONE_N:
        alone = [c for c in cs if c["N"] in FIX_ALONE_N]
        rest = [c for c in cs if c["N"] not in FIX_ALONE_N]
        if ntasks <= len(alone):
            raise SystemExit(f"L96_FIX_ALONE_N: {len(alone)} cases alone need more than {ntasks} tasks")
        return [alone[task]] if task < len(alone) else rest[task - len(alone)::ntasks - len(alone)]
    if not SAMPLES or ntasks % 2 or RUN_WINS != WINS:
        return cs[task::ntasks]
    h = ntasks // 2
    part = [c for c in cs if (c["w"] >= NWIN // 2) == (task >= h)]
    return part[task % h::h]


def case_of(name):
    for c in all_cases():
        if c["name"] == name:
            return c
    raise SystemExit(f"unknown case {name}: see --status for the grid")


def history_pts():
    return VAL_BLOCKS * HELD_PTS + STRIDE * (S_MAX - 1) + 2 * HALO + 2 + KDP


def window_end(w):
    return TRANSIENT_PTS + history_pts() + w * SPACING_PTS


def truth_len():
    return window_end(NWIN - 1) + TEST_PTS + 1


def window_at(e_end, block=1, S=S_TRAIN):
    """S training states, then a held-out block of HELD_PTS samples ending at e_end - (block - 1) HELD_PTS."""
    e = e_end - (block - 1) * HELD_PTS
    h0 = e - HELD_PTS
    last = h0 - HALO
    states = last - STRIDE * np.arange(S)[::-1]
    held = np.arange(h0 + HALO, e - HALO, STRIDE)
    return dict(e=e, h0=h0, states=states, held=held)


def window(w, block=1, S=S_TRAIN):
    """Window w: the training states, the held-out block (ridge of A, checkpoint of C), the test start e; block j > 1:
    moved back by j - 1 held-out blocks (the walk-forward fits of A).  ADJ: the training states end at the test start
    (the last one HALO samples before it, so that no target reads the test) and the held-out block lies before them."""
    if not ADJ:
        return window_at(window_end(w), block, S)
    assert block == 1
    e = window_end(w)
    states = (e - HALO) - STRIDE * np.arange(S)[::-1]
    h0 = states[0] - HALO - HELD_PTS
    return dict(e=e, h0=h0, states=states, held=np.arange(h0 + HALO, h0 + HELD_PTS - HALO, STRIDE))


def truth_file(N, outdir):
    return os.path.join(outdir, "truth", f"N{N:04d}.npy")


def _truth_try(N, outdir):
    """Integrate and store the truth of N unless it is on disk or another process holds its lock (lock
    file): True when it is on disk afterwards."""
    f = truth_file(N, outdir)
    if os.path.exists(f) and len(np.load(f, mmap_mode="r")) == truth_len():
        return True
    lock = f + ".lock"
    os.makedirs(os.path.dirname(f), exist_ok=True)
    try:
        fd_ = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if time.time() - os.path.getmtime(lock) > 3600:          # a dead integrator: take over next time
            os.remove(lock)
        return False
    os.close(fd_)
    try:
        x0 = F_FORCE * np.ones(N)
        x0[0] += 0.01
        Y = integrate(x0, truth_len())
        _atomic(f, lambda fh: np.save(fh, Y), "wb")
    finally:
        os.remove(lock)
    return True


def ensure_truths(Ns, outdir, start=0):
    """Every truth of Ns on disk; the processes of an array job integrate different N at once (each starts
    at its own place in the list and skips the ones locked by others), so all read the same trajectories."""
    Ns = list(Ns)
    Ns = Ns[start % max(1, len(Ns)):] + Ns[: start % max(1, len(Ns))]
    t0 = time.time()
    while True:
        todo = []
        for N in Ns:
            t1 = time.time()
            if not os.path.exists(truth_file(N, outdir)) and _truth_try(N, outdir):
                print(f"truth N = {N}: {truth_len()} samples ({time.time() - t1:.0f} s)", flush=True)
            if not _truth_try(N, outdir):
                todo.append(N)
        if not todo:
            return
        if time.time() - t0 > 4 * 3600:
            raise RuntimeError(f"no truth for N = {todo} after 4 h")
        time.sleep(10)


@functools.lru_cache(maxsize=2)
def truth_of(N, outdir):
    """(T, N) trajectory from <outdir>/truth (integrated and stored if missing)."""
    ensure_truths([N], outdir)
    Y = np.load(truth_file(N, outdir))
    assert len(Y) == truth_len()
    return Y


def emb(Y, idx):
    """(len(idx), N, k + 1): u at the samples idx, [..., j] = x(t - j tau)."""
    idx = np.asarray(idx)
    return np.stack([Y[idx - j * DELAY_PTS] for j in range(LPTS)], -1)


def past_of(Y, idx):
    """(len(idx), k, N): the delayed states x(t - j tau), j = 1 ... k, at the samples idx."""
    idx = np.asarray(idx)
    return np.stack([Y[idx - j * DELAY_PTS] for j in range(1, LPTS)], 1)


# ============================= RK45 for the delay equation ====================
DP_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0)
NODES = (1.0 - np.cos(np.pi * np.arange(Q_NODES) / (Q_NODES - 1))) / 2.0


def _lagrange(theta, nodes, den):
    """(B, Q) Lagrange basis on the nodes at theta (B,)."""
    d = theta[:, None, None] - nodes[None, None, :]                      # (B, 1, Q)
    r = d / den                                                          # (B, Q, Q): (theta - n_m) / (n_q - n_m)
    eye = torch.eye(len(nodes), dtype=torch.bool, device=theta.device)
    return torch.where(eye, torch.ones_like(r), r).prod(-1)


@torch.no_grad()
def dde_run(field, x0, hist, n, tol=RK_TOL, stats=None, keep_nodes=False, lags=None):
    """(B, N, n) free runs of x' = field(x(t), past) from x0 (B, N) at index 0, past = (B, k, N) the states
    lags[0], lags[1], ... samples back (default LAGS; field(x, past, rows): rows the original indices of the
    trajectories passed, for batched parameters); hist (B, m, Q, N), m >= max(lags): the m sample intervals
    before the start at the Chebyshev-Lobatto nodes (hist[:, -1] the last one), or None for an ordinary ODE
    (past None).  Step control
    of scipy's RK45 (RMS error norm, safety 0.9, factor 0.2 ... 10, no growth right after a rejection); trajectories that blow up are dropped from the batch.  keep_nodes: also
    return the nodes of every interval of the run, (B, n - 1, Q, N)."""
    B, Nv = x0.shape
    dt, dev = x0.dtype, x0.device
    nodes = torch.as_tensor(NODES, dtype=dt, device=dev)
    den = nodes[:, None] - nodes[None, :]
    den = den + torch.eye(Q_NODES, dtype=dt, device=dev)
    Pt = torch.as_tensor(RK45.P.T, dtype=dt, device=dev)                 # (4, 7): dense output
    kd = 0 if hist is None else hist.shape[1]
    lags = LAGS if lags is None else tuple(lags)
    assert not kd or max(lags) <= kd
    out = torch.full((B, Nv, n), float("nan"), dtype=dt, device=dev)
    out[..., 0] = x0
    allnodes = torch.full((B, max(n - 1, 0), Q_NODES, Nv), float("nan"), dtype=dt, device=dev) if keep_nodes else None
    rows = torch.arange(B, device=dev)
    x = x0.clone()
    buf = hist.clone() if kd else None                                   # slot c mod k: the nodes of interval c
    cur = torch.zeros(B, Q_NODES, Nv, dtype=dt, device=dev)
    cur[:, 0] = x0
    c = torch.zeros(B, dtype=torch.long, device=dev)                     # current interval: sample c to c + 1
    jj = torch.as_tensor(lags, dtype=torch.long, device=dev)

    def gather():
        if not kd:
            return None
        return buf[torch.arange(len(c), device=dev)[:, None], (c[:, None] - jj[None]) % kd]   # (b, k, Q, N)

    def fld(xs, theta, Hd):
        if not kd:
            return field(xs, None, rows)
        return field(xs, torch.einsum("bq,bjqn->bjn", _lagrange(theta, nodes, den), Hd), rows)

    Hd = gather()
    k1 = fld(x, torch.zeros(B, dtype=dt, device=dev), Hd)
    h = torch.full((B,), DT / 4, dtype=dt, device=dev)
    rem = torch.full((B,), DT, dtype=dt, device=dev)
    j = torch.ones(B, dtype=torch.long, device=dev)
    alive = torch.isfinite(x).all(-1) & (n > 1)
    rej = torch.zeros(B, dtype=torch.bool, device=dev)
    nsteps, nsamp = 0.0, 0
    for _ in range(200 * n):
        if not bool(alive.all()):                                        # drop the finished / blown-up runs
            keep = alive.nonzero()[:, 0]
            nsamp += int((j[~alive] - 1).sum())
            if len(keep) == 0:
                break
            rows, x, k1, h, rem, j, rej, cur, c = (v[keep] for v in (rows, x, k1, h, rem, j, rej, cur, c))
            if kd:
                buf = buf[keep]
            alive = alive[keep]
            Hd = gather()
        hs = torch.minimum(h, rem)
        hc = hs[:, None]
        th0 = 1.0 - rem / DT
        ks = [k1]
        for i, a in enumerate(DP_A[1:], 1):
            ks.append(fld(x + hc * sum(cc * k for cc, k in zip(a, ks) if cc), th0 + DP_C[i] * hs / DT, Hd))
        xn = x + hc * sum(cc * k for cc, k in zip(DP_B, ks) if cc)
        ks.append(fld(xn, th0 + hs / DT, Hd))
        err = hc * sum(cc * k for cc, k in zip(DP_E, ks) if cc)
        sc = tol + tol * torch.maximum(x.abs(), xn.abs())
        en = ((err / sc) ** 2).mean(-1).sqrt()
        en = torch.where(torch.isfinite(en) & torch.isfinite(xn).all(-1), en, torch.full_like(en, float("inf")))
        ok = en <= 1.0
        fac = 0.9 * en.clamp_min(1e-30) ** -0.2
        grow = torch.where(rej, fac.clamp(max=1.0), fac.clamp(max=10.0))
        cut = hs < h
        h_ok = torch.where(cut, torch.maximum(h, hs * grow), hs * grow)
        if bool(ok.any()):                                               # the nodes this step passes
            th1 = 1.0 - (rem - hs) / DT
            inside = ok[:, None] & (nodes[None, 1:-1] > th0[:, None]) & (nodes[None, 1:-1] <= th1[:, None])
            if bool(inside.any()):
                sig = (nodes[None, 1:-1] - th0[:, None]) * DT / hs[:, None]          # (b, Q - 2)
                pw = torch.stack([sig, sig ** 2, sig ** 3, sig ** 4], -1)
                y = x[:, None] + hc[:, None] * torch.einsum("bqi,ibn->bqn", pw @ Pt, torch.stack(ks))
                cur[:, 1:-1] = torch.where(inside[..., None], y, cur[:, 1:-1])
        h = torch.where(ok, h_ok, hs * fac.clamp(0.2, 1.0))
        rej = torch.where(ok, torch.zeros_like(rej), torch.ones_like(rej))
        x = torch.where(ok[:, None], xn, x)
        k1 = torch.where(ok[:, None], ks[-1], k1)
        nsteps += float(ok.sum())
        rem = torch.where(ok, rem - hs, rem)
        hit = ok & (rem <= 1e-9 * DT)
        if bool(hit.any()):
            ix = hit.nonzero()[:, 0]
            out[rows[ix], :, j[ix]] = x[ix]
            cur[ix, -1] = x[ix]
            if kd:
                buf[ix, c[ix] % kd] = cur[ix]
            if keep_nodes:
                allnodes[rows[ix], c[ix]] = cur[ix]
            cur[ix, 0] = x[ix]
            j = torch.where(hit, j + 1, j)
            c = torch.where(hit, c + 1, c)
            rem = torch.where(hit, torch.full_like(rem, DT), rem)
            Hd = gather()
        alive = (j < n) & (h >= H_MIN) & (x.abs().amax(-1) <= X_BIG)
    if stats is not None:
        stats["steps_per_sample"] = nsteps / max(1, nsamp)
    return (out, allnodes) if keep_nodes else out


def exact_t(x, past=None, rows=None):
    return (torch.roll(x, -1, -1) - torch.roll(x, 2, -1)) * torch.roll(x, 1, -1) - x + F_FORCE


@torch.no_grad()
def hist_truth(Y, idx, dev):
    """(len(idx), KDP, Q, N): the KDP = k tau / dt sample intervals before each sample idx at the nodes, by
    RK45 of the exact field from x(idx - KDP), the interval ends set to the samples."""
    if K_DELAY == 0:
        return None
    idx = np.asarray(idx)
    _, nd = dde_run(exact_t, _t(Y[idx - KDP], dev), None, KDP + 1, keep_nodes=True)
    for i in range(KDP):
        nd[:, i, 0] = _t(Y[idx - KDP + i], dev)
        nd[:, i, -1] = _t(Y[idx - KDP + i + 1], dev)
    return nd


# ============================= model A: quadratic NG-RC on u ==================
def flat(x, past):
    """(B, N (k + 1)) variable-major: u[b, v (k + 1) + j] = x_v(t - j tau)."""
    if past is None:
        return x
    return torch.cat([x[:, None], past], 1).transpose(1, 2).reshape(x.shape[0], -1)


def lib_field(lib, W):
    if W.dim() == 2:
        return lambda x, past, rows=None: lib.field(flat(x, past), W)
    return lambda x, past, rows: lib.field(flat(x, past), W[rows])


def select_library(Y, N, w, dev, S=S_TRAIN):
    """Walk-forward ridge of A on the delay input: free runs of the DDE from the truth's
    past."""
    paths = []
    win1 = window(w, S=S)
    e_val = win1["h0"] + HELD_PTS if ADJ else window_end(w)  # ADJ: the walk-forward blocks lie before the training data
    for jb in range(1, VAL_BLOCKS + 1):
        win = window_at(e_val, jb, S)
        if win["states"][0] - max(HALO, KDP) < (TRANSIENT_PTS if ADJ else 0):
            if ADJ:
                raise RuntimeError(f"window {w}: validation block {jb} reaches the transient")
            break
        st = win["states"]
        Xs = Y[st]
        U = emb(Y, st).reshape(len(st), -1)
        lib = ngrc.make_lib(_t(U, dev), _t(fd(Y, st), dev), Xs.mean(), Xs.std(), dev)
        paths.append((lib, win["h0"], Y[win["h0"]: win["h0"] + HELD_PTS].T))
    seen = {}
    D = N * LPTS
    lim = 4e7 // (N * p_lib(N)) if isinstance(paths[0][0], ngrc.Library) else 2e9 // (S * max(D, N))
    kmax = max(1, int(lim))

    def run(betas):
        betas = [float(b) for b in betas if float(b) not in seen]
        if not betas:
            return
        v = np.zeros((len(betas), len(paths)))
        ar = np.zeros_like(v)
        for jb, (lib, h0, tr) in enumerate(paths):
            hist = hist_truth(Y, [h0], dev)
            for k0 in range(0, len(betas), kmax):
                bs = betas[k0: k0 + kmax]
                W = torch.stack([lib.W(b) for b in bs])
                x = _t(Y[h0], dev)[None].repeat(len(bs), 1)
                runs = dde_run(lib_field(lib, W), x, None if hist is None else hist.repeat(len(bs), 1, 1, 1),
                               HELD_PTS).cpu().numpy()
                for k in range(len(bs)):
                    v[k0 + k, jb], ar[k0 + k, jb] = vpt_sel(runs[k], tr)
        for k, b in enumerate(betas):
            seen[b] = dict(beta=b, vpt=float(v[k].mean()), area=float(ar[k].mean()), vpt_blocks=v[k].tolist())

    def best():
        tr = sorted(seen.values(), key=lambda t: t["beta"])
        i = int(np.lexsort((-np.log10([t["beta"] for t in tr]), [t["area"] for t in tr],
                            [-t["vpt"] for t in tr]))[0])
        return tr, i

    run(BETA_GRID)
    tr, i = best()
    lo, hi = np.log10(min(BETA_GRID)), np.log10(max(BETA_GRID))
    cc = np.log10(tr[i]["beta"])
    nr = int(round(REFINE_HALFWIDTH / REFINE_STEP))
    run([10.0 ** (cc + q * REFINE_STEP) for q in range(-nr, nr + 1)
         if lo - 1e-9 <= cc + q * REFINE_STEP <= hi + 1e-9])
    tr, i = best()
    lb = np.log10(tr[i]["beta"])
    if ADJ:                                       # the final fit: the training states, which end at the test start
        st = win1["states"]
        Xs = Y[st]
        lib = ngrc.make_lib(_t(emb(Y, st).reshape(len(st), -1), dev), _t(fd(Y, st), dev), Xs.mean(), Xs.std(), dev)
    else:
        lib = paths[0][0]
    sel = dict(beta=tr[i]["beta"], vpt_val=tr[i]["vpt"], vpt_blocks=tr[i]["vpt_blocks"], n_blocks=len(paths),
               at_edge=bool(lb <= lo + 1e-9 or lb >= hi - 1e-9), mode=lib.mode, p=lib.p,
               trace=[dict(beta=t["beta"], vpt=t["vpt"]) for t in tr])
    return lib, lib.W(sel["beta"]), sel


# ============================= evaluation =====================================
@torch.no_grad()
def field_metrics(field, Y, idx, dev, chunk=250):
    """Relative field error against the nine-point derivative, and the one-step error (DDE RK45 from the
    truth's past) relative to the increment, on the samples idx."""
    idx = np.asarray(idx)
    f, x1 = [], []
    for i in range(0, len(idx), chunk):
        ic = idx[i: i + chunk]
        x = _t(Y[ic], dev)
        pa = _t(past_of(Y, ic), dev) if K_DELAY else None
        f.append(field(x, pa, torch.arange(len(ic), device=dev)).cpu().numpy())
        x1.append(dde_run(field, x, hist_truth(Y, ic, dev), 2)[..., 1].cpu().numpy())
    f, x1 = np.concatenate(f), np.concatenate(x1)
    tgt = fd(Y, idx)
    inc = Y[idx + 1] - Y[idx]
    with np.errstate(all="ignore"):
        fe = float(np.sqrt(np.mean((f - tgt) ** 2) / np.mean(tgt ** 2)))
        oe = float(np.sqrt(np.mean((x1 - Y[idx + 1]) ** 2) / np.mean(inc ** 2)))
    return fe, oe


@torch.no_grad()
def evaluate(field, Y, win, dev):
    e = win["e"]
    truth = Y[e: e + TEST_PTS].T
    pred = dde_run(field, _t(Y[e], dev)[None], hist_truth(Y, [e], dev), TEST_PTS)[0].cpu().numpy()
    vpt, area, rmse = scores(pred, truth)
    fe_tr, oe_tr = field_metrics(field, Y, win["states"], dev)
    fe_h, oe_h = field_metrics(field, Y, win["held"], dev)
    xh = Y[win["held"]]
    ex = (np.roll(xh, -1, -1) - np.roll(xh, 2, -1)) * np.roll(xh, 1, -1) - xh + F_FORCE
    pa = _t(past_of(Y, win["held"]), dev) if K_DELAY else None
    fh = field(_t(xh, dev), pa, torch.arange(len(xh), device=dev)).cpu().numpy()
    with np.errstate(all="ignore"):
        fe_x = float(np.sqrt(np.mean((fh - ex) ** 2) / np.mean(ex ** 2)))
    return dict(vpt=vpt, area=area, finite=bool(np.isfinite(pred).all()), field_err_train=fe_tr,
                field_err_held=fe_h, field_err_exact_held=fe_x, onestep_train=oe_tr, onestep_held=oe_h), pred, rmse


@torch.no_grad()
def select_checkpoint(ring, snaps, Y, win, mu, sd, dev):
    its = sorted(snaps)
    ths = torch.stack([snaps[i] for i in its])
    h0 = win["h0"]
    truth = Y[h0: h0 + HELD_PTS].T
    x0 = _t(Y[h0], dev)[None].repeat(len(its), 1)
    hist = hist_truth(Y, [h0], dev)
    runs = dde_run(ring.field_k(ths, mu, sd), x0, None if hist is None else hist.repeat(len(its), 1, 1, 1),
                   HELD_PTS).cpu().numpy()
    tab = []
    for k, i in enumerate(its):
        v, ar = vpt_sel(runs[k], truth)
        fe, _ = field_metrics(ring.field(snaps[i], mu, sd), Y, win["held"], dev)
        tab.append(dict(it=i, vpt_held=v, area_held=ar, field_err_held=fe if np.isfinite(fe) else 1e30))
    best = max(tab, key=lambda t: (t["vpt_held"], -t["field_err_held"]))
    return best["it"], tab


def train_ring(N, Y, win, mu, sd, dev, seed, deadline=None, log=None, n_iter=N_ITER, uniform=True, chi=CHI,
               rseed=None):
    ring = (tnl.DRing if uniform else tnl.NURing)(N, chi, LPTS, dev=dev)
    z = _t((emb(Y, win["states"]) - mu) / sd, dev)
    y = _t(fd(Y, win["states"]), dev)
    A0 = ring.local_start(torch.Generator().manual_seed(seed))
    if INIT_READOUT == "rand":                    # no closed-form fit: a small random readout (seed rseed), then LM
        shape = (chi, chi) if uniform else (N, chi, chi)
        B0 = (RAND_B_SD * torch.randn(shape, generator=torch.Generator().manual_seed(rseed),
                                      dtype=torch.float64)).to(A0.device)
    else:                                         # the least-squares readout of the start cores
        B0 = ring.readout(A0, z, y)
    th0 = ring.pack(A0, B0)
    tr = tnl.lm(ring, th0, z, y, n_iter, deadline=deadline, log=log,
               dual=ring.P >= LM_DUAL_MIN_P and ring.P > y.numel())
    it, tab = select_checkpoint(ring, tr["snaps"], Y, win, mu, sd, dev)
    th = tr["snaps"][it]
    info = dict(n_params=ring.P, iters=tr["iters"], why=tr["why"], rel_train_final=tr["rel"],
                ckpt=it, ckpts=tab, sec_train=round(tr["sec"], 1),
                rel_train_ckpt=float(tr["hist"][min(it, len(tr["hist"]) - 1), 1]))
    return ring, th, info, tr["hist"]


# ============================= one case =======================================
def side_of(Y, win, tail=TAIL_PTS):
    """The training states of the last `tail` samples before the test start and the figure arrays: their one-step
    target times relative to the test start, and the truth over that span up to the test start."""
    st_all, e = win["states"], win["e"]
    st = st_all[st_all > st_all[-1] - tail]
    return st, dict(os_t=(st + 1 - e) * DT, os_t_seg=np.arange(-tail, 1) * DT, os_seg=_f32(Y[e - tail: e + 1]))


@torch.no_grad()
def onestep_at(field, Y, st, dev):
    """One RK45 step of the learned DDE from the true state and past at the samples st: predictions, RMS errors."""
    x1 = dde_run(field, _t(Y[st], dev), hist_truth(Y, st, dev), 2)[..., 1].cpu().numpy()
    return x1, np.sqrt(np.mean((x1 - Y[st + 1]) ** 2, -1))


def _f32(a):
    with np.errstate(over="ignore"):
        return np.asarray(a, dtype=np.float32)


def a_failed_at(outdir, N):
    """fixedS: the case of this N in outdir whose NG-RC could not be run (not skipped itself), else None."""
    for f in sorted(glob.glob(os.path.join(outdir, f"N{N:04d}_*.json"))):
        try:
            a = json.load(open(f))["models"].get("A", {})
        except (OSError, ValueError, KeyError):
            continue
        if "failed" in a and not a.get("skipped"):
            return os.path.basename(f)[:-5]
    return None


def run_case(c, outdir, dev=None, deadline=None, quiet=False, n_iter=N_ITER):
    t0 = time.time()
    torch.set_default_dtype(torch.float64)
    N, w, name, S = c["N"], c["w"], c["name"], c.get("S", S_TRAIN)
    run = (c["model"],) if "model" in c else MODELS     # thresholds grid: one model a case
    if FIXS and N > FIX_B_MAX_N:
        run = tuple(m for m in run if m != "B")
    chi = c.get("chi") or CHI
    Y = truth_of(N, outdir)
    win = window(w, S=S)
    e = win["e"]
    out = dict(name=name, kind=c["kind"], N=N, S=S, chi=chi, k=K_DELAY, delay_pts=DELAY_PTS, window=w,
               dt=DT, p=p_lib(N), test_start=e * DT, truth_sha1=fingerprint(Y), models={},
               **(dict(geometry="adjacent") if ADJ else {}),
               **(dict(init_readout=INIT_READOUT) if INIT_READOUT != "ls" else {}))
    arr = {}
    if c["kind"] == "base":
        truth = Y[e: e + TEST_PTS].T
        rng = np.random.default_rng(_seed(name, "perturb"))
        xi = rng.standard_normal(N)
        x0p = Y[e] + PERTURB * np.sqrt(np.mean(Y[e] ** 2)) * xi / np.sqrt(np.mean(xi ** 2))
        ref = integrate(x0p, TEST_PTS).T
        vpt, area, rmse = scores(ref, truth)
        out["models"]["ref"] = dict(vpt=vpt, area=area)
        arr.update(truth=_f32(truth), pred_ref=_f32(ref), rmse_ref=_f32(rmse))
    else:
        Xs = Y[win["states"]]
        mu, sd = float(Xs.mean()), float(Xs.std())
        out.update(mu=mu, sd=sd)
        if ADJ:                                   # the figures' training side and the test truth
            st_os, side = side_of(Y, win)
            arr.update(side, truth=_f32(Y[e: e + TEST_PTS].T))
        prev_a = a_failed_at(outdir, N) if FIXS and "A" in run else None
        if prev_a:                                # fixedS: NG-RC could not be run at this N in another window:
            out["models"]["A"] = dict(failed=f"not run: NG-RC failed at this N in {prev_a}", skipped=True,
                                      p=p_lib(N))       # not accessible, skipped in the remaining windows
            print(f"{name}: A skipped (failed at N = {N} in {prev_a})", flush=True)
        elif "A" in run:
            t1 = time.time()
            try:
                lib, W, sel = select_library(Y, N, w, dev, S)
                sc, pred, rmse = evaluate(lib_field(lib, W), Y, win, dev)
            except Exception as ex:               # fixedS: an NG-RC that cannot be run (memory, ...) is recorded
                if not FIXS:                      # with its reason; the case keeps the other models
                    raise
                out["models"]["A"] = dict(failed=f"{type(ex).__name__}: {str(ex)[:300]}", p=p_lib(N),
                                          sec=round(time.time() - t1, 1))
                print(f"{name}: A FAILED {out['models']['A']['failed'][:200]}", flush=True)
                lib = W = None
                if dev and str(dev).startswith("cuda"):
                    torch.cuda.empty_cache()
            else:
                out["models"]["A"] = dict(sc, sec=round(time.time() - t1, 1),
                                          **{k: v for k, v in sel.items() if k != "trace"})
                arr.update(pred_A=_f32(pred), rmse_A=_f32(rmse))
                if ADJ:
                    arr["os_pred_A"], arr["os_err_A"] = onestep_at(lib_field(lib, W), Y, st_os, dev)
                if not quiet:
                    print(f"{name}: A (p {p_lib(N)}, {sel['mode']}, beta {sel['beta']:.0e}): VPT "
                          f"{sc['vpt']['0.4']:.2f}, field held {sc['field_err_held']:.1e} ({time.time() - t1:.0f} s)",
                          flush=True)
            del lib, W
        for tag in [m for m in ("B", "C") if m in run]:             # B non-uniform ring, C shared-core ring
            t1, failed = time.time(), None
            try:
                ring, th, info, hist = train_ring(N, Y, win, mu, sd, dev, _seed(name, tag), deadline=deadline,
                                                  log=None if quiet else 100, n_iter=n_iter, uniform=tag == "C",
                                                  chi=chi, rseed=_seed(name, "rand"))
                sc, pred, rmse = evaluate(ring.field(th, mu, sd), Y, win, dev)
            except Exception as ex:               # fixedS: a non-uniform ring that does not fit (memory, time) is
                if not (FIXS and tag == "B"):     # recorded with its reason, the case keeps the other models
                    raise
                failed = f"{type(ex).__name__}: {str(ex)[:300]}"
            if failed:
                out["models"][tag] = dict(failed=failed, n_params=N * (2 * LPTS + 1) * chi ** 2,
                                          sec=round(time.time() - t1, 1))
                print(f"{name}: {tag} FAILED {failed[:200]}", flush=True)
                if dev and str(dev).startswith("cuda"):
                    torch.cuda.empty_cache()
                continue
            out["models"][tag] = dict(sc, **info)
            arr.update({f"pred_{tag}": _f32(pred), f"rmse_{tag}": _f32(rmse), f"hist_{tag}": hist,
                        f"theta_{tag}": th.cpu().numpy()})
            if ADJ:
                arr[f"os_pred_{tag}"], arr[f"os_err_{tag}"] = onestep_at(ring.field(th, mu, sd), Y, st_os, dev)
            if not quiet:
                print(f"{name}: {tag} ({ring.P} parameters, checkpoint {info['ckpt']}): VPT {sc['vpt']['0.4']:.2f}, "
                      f"field train {sc['field_err_train']:.1e} held {sc['field_err_held']:.1e}, "
                      f"one-step held {sc['onestep_held']:.1e} ({info['sec_train']:.0f} s)", flush=True)
    out.update(sec=round(time.time() - t0, 1), host=os.uname()[1], device=str(dev or "cpu"))
    if dev and str(dev).startswith("cuda"):
        out["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated(dev) / 1e9, 2)
    base = os.path.join(outdir, name)
    _atomic(base + ".npz", lambda fh: np.savez_compressed(fh, **arr), "wb")
    _atomic(base + ".json", lambda fh: json.dump(out, fh, indent=1))
    return out


# ============================= self-test ======================================
def check(dev=None):
    """(i) the ring's sweep Jacobian against autodiff, and at k = 0 the ring against the ring without delays (tnl.Ring); (ii) the
    RK45 of dde_run on the exact field against the truth (one step, 2 t.u.) and its interval nodes against
    DOP853; (iii) dde_run on a delay equation against the method of steps by DOP853; (iv) KLib against
    ngrc.Library in its dual mode; (v) LM lowers the error of a small delay ring by orders of magnitude."""
    torch.set_default_dtype(torch.float64)
    ok = True
    g = torch.Generator().manual_seed(0)
    ring = tnl.DRing(5, 4, 3, dev=dev)
    th = (0.4 * torch.randn(ring.P, generator=g)).to(dev)
    z = torch.randn(6, 5, 3, generator=g).to(dev)
    y, J = ring.jacobian(th, z, mem=8 * 5 * (ring.nA + 16) * 4 * 2)      # chunks of two samples
    Jad = torch.autograd.functional.jacobian(lambda t: ring.forward(t, z).reshape(-1), th)
    dj = float((J - Jad).abs().max() / Jad.abs().max())
    dy = float((y - ring.forward(th, z)).abs().max())
    r1, rr = tnl.DRing(9, 8, 1, dev=dev), tnl.Ring(9, 8, True, dev=dev)
    th1 = (0.3 * torch.randn(r1.P, generator=g)).to(dev)
    z1 = torch.randn(7, 9, generator=g).to(dev)
    y1, J1 = r1.jacobian(th1, z1[..., None])
    y2, J2 = rr.jacobian_pairs(th1, z1)
    d0 = float(max((y1 - y2).abs().max() / y2.abs().max(), (J1 - J2).abs().max() / J2.abs().max()))
    good = dj < 1e-12 and dy < 1e-12 and d0 < 1e-12
    ok &= good
    print(f"  (i) delay ring N = 5, chi = 4, k = 2: sweep Jacobian vs autodiff {dj:.1e} (y {dy:.1e}); k = 0 vs "
          f"the ring without delays {d0:.1e}: {'ok' if good else 'FAILED'}")
    x0 = F_FORCE * np.ones(8)
    x0[0] += 0.01
    Y = integrate(x0, 4000)[1000:]
    idx = np.arange(HALO + 10, len(Y) - HALO - 1)
    x1 = dde_run(exact_t, _t(Y[idx], dev), None, 2)[..., 1].cpu().numpy()
    oe = float(np.sqrt(np.mean((x1 - Y[idx + 1]) ** 2) / np.mean((Y[idx + 1] - Y[idx]) ** 2)))
    st = {}
    run = dde_run(exact_t, _t(Y[:1], dev), None, 201, stats=st)[0].cpu().numpy()
    de = float(np.abs(run - Y[:201].T).max() / np.abs(Y[:201]).max())
    sol = solve_ivp(l96, (0, 3 * DT), Y[100], method="DOP853", rtol=1e-13, atol=1e-13, dense_output=True)
    _, nd = dde_run(exact_t, _t(Y[100:101], dev), None, 4, keep_nodes=True)
    tq = (np.arange(3)[:, None] + NODES[None]) * DT
    dn = float(np.abs(nd[0].cpu().numpy() - sol.sol(tq.ravel()).T.reshape(3, Q_NODES, 8)).max() / np.abs(Y).max())
    good = oe < 1e-8 and de < 1e-8 and dn < 1e-10
    ok &= good
    print(f"  (ii) RK45 of the exact field: one step {oe:.1e}, 2 t.u. {de:.1e} ({st['steps_per_sample']:.1f} steps per "
          f"sample), interval nodes vs DOP853 {dn:.1e}: {'ok' if good else 'FAILED'}")
    gam = 2.0                                                            # x' = l96(x) + gam (x(t - tau) - x(t - 2 tau))
    test_f = lambda x, past, rows=None: exact_t(x) + gam * (past[:, 0] - past[:, 1])
    tau = DELAY_PTS * DT
    t_hist = solve_ivp(l96, (0, 2 * tau), Y[200], method="DOP853", rtol=1e-13, atol=1e-13, dense_output=True)
    segs = [lambda t, s=t_hist.sol: s(t + 2 * tau)]                        # x(t) for t in [-2 tau, 0]
    pieces, xs, nint = [], t_hist.sol(2 * tau).copy(), 100
    xstart = xs.copy()
    past_fn = lambda t: segs[0](t) if t <= 0 else pieces[min(int(np.floor(t / DT + 1e-12)), len(pieces) - 1)](t)
    ref = [xs.copy()]
    for i in range(nint):
        a = i * DT
        rhs = lambda t, x: l96(0, x) + gam * (past_fn(t - tau) - past_fn(t - 2 * tau))
        s = solve_ivp(rhs, (a, a + DT), xs, method="DOP853", rtol=1e-13, atol=1e-13, dense_output=True)
        pieces.append(s.sol)
        xs = s.y[:, -1]
        ref.append(xs.copy())
    ref = np.array(ref).T
    hist = torch.stack([_t(np.stack([t_hist.sol((i + NODES[q]) * DT) for q in range(Q_NODES)]), dev)
                        for i in range(2 * DELAY_PTS)])[None]
    got = dde_run(test_f, _t(xstart[None], dev), hist, nint + 1, lags=(DELAY_PTS, 2 * DELAY_PTS))[0].cpu().numpy()
    dd = float(np.abs(got - ref).max() / np.abs(ref).max())
    good = dd < 1e-9
    ok &= good
    print(f"  (iii) delay equation x' = l96(x) + 2 (x(t - tau) - x(t - 2 tau)), tau = {tau:g}, 1 t.u.: dde_run vs method of steps "
          f"{dd:.1e}: {'ok' if good else 'FAILED'}")
    U = torch.randn(60, 12, generator=g, dtype=torch.float64).to(dev)
    Yt = torch.randn(60, 4, generator=g, dtype=torch.float64).to(dev)
    L1 = ngrc.Library(12, 0.3, 1.7, dev).fit(U * 1.7 + 0.3, Yt)
    L2 = ngrc.KLib(12, 0.3, 1.7, dev).fit(U * 1.7 + 0.3, Yt)
    uq = (torch.randn(9, 12, generator=g, dtype=torch.float64).to(dev)) * 1.7 + 0.3
    dk = max(float((L1.field(uq, L1.W(b)) - L2.field(uq, L2.W(b))).abs().max() / L1.field(uq, L1.W(b)).abs().max())
             for b in (1e-8, 1e-3, 1.0))
    good = L1.mode == "dual" and dk < 1e-8
    ok &= good
    print(f"  (iv) kernel NG-RC vs ngrc.Library (dual), D = 12, p = 91, S = 60: {dk:.1e}: {'ok' if good else 'FAILED'}")
    stt = np.arange(HALO + 10 + KDP, HALO + 10 + KDP + 5 * 300, 5)
    mu, sd = float(Y[stt].mean()), float(Y[stt].std())
    z, y = _t((emb(Y, stt) - mu) / sd, dev), _t(fd(Y, stt), dev)
    ring = tnl.DRing(8, 8, LPTS, dev=dev)
    A0 = ring.local_start(torch.Generator().manual_seed(1))
    th0 = ring.pack(A0, ring.readout(A0, z, y))
    tr = tnl.lm(ring, th0, z, y, 150)
    good = tr["rel"] < 1e-2 * tr["hist"][0, 1]
    ok &= good
    print(f"  (v) delay ring N = 8, k = {K_DELAY}, 300 states, 150 LM iterations: relative error {tr['hist'][0, 1]:.1e} -> "
          f"{tr['rel']:.1e} ({tr['sec']:.0f} s): {'ok' if good else 'FAILED'}")
    nu = tnl.NURing(5, 4, 3, dev=dev)
    thn = (0.4 * torch.randn(nu.P, generator=g)).to(dev)
    zn = torch.randn(7, 5, 3, generator=g).to(dev)
    yn, Jn = nu.jacobian(thn, zn, mem=8 * 25 * 16 * 7 * 2 * 3)           # chunks of three samples
    Jad = torch.autograd.functional.jacobian(lambda t: nu.forward(t, zn).reshape(-1), thn)
    dj = float((Jn - Jad).abs().max() / Jad.abs().max())
    dy = float((yn - nu.forward(thn, zn)).abs().max())
    d1 = tnl.DRing(5, 4, 3, dev=dev)
    A1, B1 = d1.unpack(th)                                               # the first test's shared ring
    de = float((nu.forward(nu.pack(A1[None].expand(5, -1, -1, -1, -1), B1[None].expand(5, -1, -1)), zn)
                - d1.forward(th, zn)).abs().max())
    nu = tnl.NURing(8, 8, LPTS, dev=dev)
    A0 = nu.local_start(torch.Generator().manual_seed(1))
    trn = tnl.lm(nu, nu.pack(A0, nu.readout(A0, z, y)), z, y, 30)
    good = dj < 1e-12 and dy < 1e-12 and de < 1e-12 and trn["rel"] < 1e-1 * trn["hist"][0, 1]
    ok &= good
    print(f"  (vi) non-uniform delay ring: Jacobian vs autodiff {dj:.1e} (y {dy:.1e}), equal sites vs the shared ring "
          f"{de:.1e}; N = 8, 300 states, 30 LM iterations: {trn['hist'][0, 1]:.1e} -> {trn['rel']:.1e} ({trn['sec']:.0f} s): "
          f"{'ok' if good else 'FAILED'}")
    print("check passed" if ok else "CHECK FAILED")
    return ok


# ============================= driver =========================================
def _avoid_isolated():
    """Move this process onto the CPUs of its allocation that the kernel load-balances (some cluster
    nodes isolate some CPUs)."""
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


def devices(device):
    if device == "cuda":
        return [f"cuda:{g}" for g in range(max(1, torch.cuda.device_count()))]
    return [device]



def status(outdir, ntasks=None):
    cs = all_cases()
    kinds = {}
    for c in cs:
        k = kinds.setdefault(c["kind"], [0, 0])
        k[1] += 1
        k[0] += os.path.exists(os.path.join(outdir, c["name"] + ".json"))
    print(f"delay grid k = {K_DELAY}: {sum(v[0] for v in kinds.values())}/{len(cs)} cases done in {outdir}: " +
          ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in kinds.items()))
    if ntasks:
        todo = [g for g in range(ntasks) if any(not os.path.exists(os.path.join(outdir, c["name"] + ".json"))
                                                for c in task_cases(cs, g, ntasks))]
        print("tasks with missing cases (--array):", ",".join(map(str, todo)) or "none")


def protocol():
    return dict(method="field target (nine-point FD) with delays, DDE RK45 free runs, delay ring by geodesic LM",
                k=K_DELAY, delay_pts=DELAY_PTS, q_nodes=Q_NODES, N_list=list(N_LIST), S=S_TRAIN, nwin=NWIN,
                F=F_FORCE, dt=DT, rk45_tol=RK_TOL, x_big=X_BIG, h_min=H_MIN,
                transient_pts=TRANSIENT_PTS, stride=STRIDE, held_pts=HELD_PTS, test_pts=TEST_PTS,
                spacing_pts=SPACING_PTS, thrs=THRS, thr_sel=THR_SEL, val_blocks=VAL_BLOCKS,
                beta_grid=[BETA_GRID[0], BETA_GRID[-1]], perturb=PERTURB, chi=CHI, local_map="(1, z) per site",
                noise=NOISE, noise_n=NOISE_N, n_iter=N_ITER, ckpt_every=tnl.CKPT_EVERY, lm=tnl.LM_SET,
                **(dict(geometry="adjacent: training states end at the test start, held-out block before them",
                        windows=list(WINS)) if ADJ else {}),
                **(dict(grid="samples: N x S x windows, the windows placed for the largest S", S_list=list(S_LIST))
                   if SAMPLES and not LOW and not NU else {}),
                **(dict(grid="samples_low: N x S x windows, S = 10 ... 99, the windows of the samples grid (placed for S = "
                        f"{S_MAX})", S_list=list(S_LIST)) if LOW else {}),
                **(dict(grid="samples_nu: N x S x windows, S = 10 ... 99 and the samples grid's S, its windows (placed for "
                        f"S = {S_MAX}); " + ("the non-uniform ring B only" if MODELS == ("B",) else
                                             "models " + ", ".join(MODELS)), S_list=list(S_LIST), models=list(MODELS))
                   if NU else {}),
                **(dict(models=list(MODELS)) if os.environ.get("L96_MODELS") and not (NU or FIXS) else {}),
                **(dict(init_readout=f"rand: N(0, {RAND_B_SD:g}^2) entries, no closed-form fit")
                   if INIT_READOUT != "ls" else {}),
                **(dict(grid=f"thresholds ({THR_PART}): the S around each model's predicted training edge, S = p_f "
                        "(NG-RC) or (2 (k + 1) + 1) chi^2 / N (TN-NG-RC)", points=[list(p) for p in THR_POINTS],
                        S_points={f"{m}{x or ''}_N{N}": list(thr_S(m, N, x)) for m, N, x in THR_POINTS},
                        f_A=list(THR_F_A), f_C=list(THR_F_C), s_max=S_MAX) if THR else {}),
                **(dict(grid=f"fixedS: N x windows at S = {FIX_S}, the samples grid's windows; models " +
                        (f"A, B (N <= {FIX_B_MAX_N}), C" if MODELS == ("A", "B", "C") else ", ".join(MODELS)),
                        S_fixed=FIX_S, models=list(MODELS), B_max_N=FIX_B_MAX_N,
                        **({} if MODELS == ("A", "B", "C") and RUN_WINS == (0, 1)
                           else dict(windows_run=list(RUN_WINS)))) if FIXS else {}),
                **(dict(lm_dual_min_p=LM_DUAL_MIN_P) if FIXS and "B" in MODELS and
                   FIX_B_MAX_N * (2 * LPTS + 1) * CHI ** 2 >= LM_DUAL_MIN_P else {}))


def fix_config(outdir):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "config.json")
    cfg = json.loads(json.dumps(protocol()))
    if os.path.exists(path):
        with open(path) as fh:
            if json.load(fh) != cfg:
                sys.exit(f"{path} holds another protocol; use another --outdir")
        return
    _atomic(path, lambda fh: json.dump(cfg, fh, indent=1, sort_keys=True))


def _job(job):
    c, outdir, dev, end, quiet, n_iter = job
    torch.set_num_threads(1 if dev else int(os.environ.get("L96_CPU_THREADS", max(1, os.cpu_count() // 2))))
    if end is not None and time.time() > end - 1800:
        return None
    try:
        r = run_case(c, outdir, dev=dev, deadline=None if end is None else end - 900, quiet=quiet, n_iter=n_iter)
    except Exception as ex:
        print(f"{c['name']}: FAILED {type(ex).__name__}: {ex}", flush=True)
        return None
    m = r["models"]
    print(f"{c['name']}: done in {r['sec']:.0f} s; VPT(0.4) " +
          ", ".join(f"{k} {v['vpt']['0.4']:.2f}" if "vpt" in v else f"{k} failed" for k, v in m.items()), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", default=None)
    ap.add_argument("--task", type=int, default=None)
    ap.add_argument("--ntasks", type=int, default=8)
    ap.add_argument("--kinds", default="main,base")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--iters", type=int, default=N_ITER)
    ap.add_argument("--time-budget", type=float, default=None, dest="time_budget")
    ap.add_argument("--skip-existing", action="store_true", dest="skip_existing")
    ap.add_argument("--truth-only", action="store_true", dest="truth_only")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    if a.device == "cpu":
        a.device = None
    if a.check:
        sys.exit(0 if check(devices(a.device)[0] if a.device else None) else 1)
    outdir = os.path.abspath(a.outdir or os.path.join(RESULTS, "local_results_delay"))
    if a.status:
        status(outdir, a.ntasks)
        return
    fix_config(outdir)
    _avoid_isolated()
    kinds = set(a.kinds.split(","))
    if a.cases:
        cases = [case_of(n) for n in a.cases]
    else:
        cs = [c for c in all_cases() if c["kind"] in kinds]
        cases = task_cases(cs, a.task, a.ntasks) if a.task is not None else cs
    if a.skip_existing:
        cases = [c for c in cases if not os.path.exists(os.path.join(outdir, c["name"] + ".json"))]
    ensure_truths(sorted({c["N"] for c in cases}), outdir, start=a.task or 0)
    if a.truth_only:
        return
    end = time.time() + a.time_budget if a.time_budget else None
    devs = devices(a.device)
    quiet = a.workers > 1 or len(cases) > 1
    jobs = [(c, outdir, devs[j % len(devs)], end, quiet, a.iters) for j, c in enumerate(cases)]
    print(f"{len(jobs)} case(s), {a.workers} worker(s), devices {devs}, outdir {outdir}", flush=True)
    if a.workers <= 1 or len(jobs) <= 1:
        for j in jobs:
            _job(j)
    else:
        with ProcessPoolExecutor(min(a.workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
            list(ex.map(_job, jobs))


if __name__ == "__main__":
    main()
