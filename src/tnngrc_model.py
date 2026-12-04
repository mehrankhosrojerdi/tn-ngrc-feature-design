"""
TN-NG-RC started at NG-RC (Lorenz 63, double scroll): a ring of tensor cores whose masked environment
entries are exactly the quadratic NG-RC library (ngrc_model.ngrc_path), so that at the start TN-NG-RC
equals NG-RC; then the cores are trained (SGD) with the exact ridge readout.

Window.  N variables, L points per variable (x_t, x_{t-1}, ..., x_{t-L+1}): d = N L entries,
variable-major, site s = var L + delay (ngrc_model.delay_embedding).  Every entry is z-scored with its
variable's training mean and standard deviation and lifted by the local map phi(z) = (1, z, z^2)
(``prepare``).

NG-RC at the start (ngrc_model.ngrc_path).  The quadratic library of the window -- the constant, the d
entries, their squares and pairwise products, 1 + d + d(d + 1)/2 columns in the order of
ngrc_model.monomials -- every column standardised on the training data (the constant left at 1); readout
W = the ridge solution at the relative ridge lambda = beta trace(F^T F) / n_features.

Cores (``pdf_cores``, the construction).  Bond basis |0> (hub), |1> ... |d> (sites), |q> (sink), chi = d + 2,

    A_s^(0) = I,   A_s^(1) = |s><0| + |0><s|,   A_s^(2) = |s><q|,
    C_s(z_s) = I + z_s A_s^(1) + z_s^2 A_s^(2).

Output i cuts the periodic ring at its variable's current entry (``cut_orders``); its environment
E_i(z) = prod_r C_{pi_i(r)}(z_{pi_i(r)}) is exactly

    E_i = I + sum_s z_s (|s><0| + |0><s|) + sum_s z_s^2 |s><q|
            + sum_{r<r'} z_pi(r) z_pi(r') |pi(r)><pi(r')|,

and the mask (``mask_positions``) picks one entry per monomial: E_00 = 1, E_s0 = z_s,
E_sq = z_s^2, E_st = z_s z_t (s before t in pi_i, else E_ts) -- the complete quadratic library e_i.

Readout at NG-RC (``readout_map``).  With x_s = mu_s + sd_s z_s every standardised NG-RC column is
an exact linear combination of the masked z-monomials, F = e_i M (M fixed by the training
statistics).  With B = W^T the prediction yhat_i = F_i B[:, i] = Tr(B_i E_i) (B_i: a sparse
readout matrix) is NG-RC's exactly.

Computation (``Model``).  The cut of output i starts at a block boundary, so with the block matrices
P_v (the product of the L site matrices of variable v), E_i = P_i ... P_{N-1} P_0 ... P_{i-1} =
S_i R_i: suffix and prefix products, about 3N matrix products for all N cuts instead of N^2.
Predictions use Tr(B_i E_i) = <W_i, E_i> (W_i = B_i^T), so the A-step never forms the features; the
B-step accumulates the Gram matrices of the masked entries over chunks of inputs and maps them with
M (``_Passes``).  Same numbers as the direct products up to round-off (``selftest``).

Training (``train_alternating``).  On NG-RC's objective at NG-RC's lambda,
J(A, B) = (||Y - Yhat(A, B)||^2 + lambda ||B||^2) / n: rounds of ``sgd_steps`` mini-batch SGD steps
on the cores with B fixed (Nesterov momentum, gradient norm clipped), then B = the exact ridge
solution; a round that raises J is undone and the step size halved, otherwise it grows by 1.5; stop
when the best J improves by less than ``tol`` over ``patience`` rounds, after ``max_rounds`` or at a
deadline.  The A-step runs in ``dtype`` (float32 by default) on the CPU or a GPU; the B-step, J and
the keep/undo decision in float64.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import comb

import numpy as np
import scipy.sparse as sp
import torch

from ngrc_model import delay_embedding, monomials, ngrc_path      # the NG-RC that TN-NG-RC starts from


def prepare(Y, N, L, tsp, n):
    """Training data of the n pairs whose inputs are the windows at t = tsp ... tsp + n - 1:
    targets Yd (n, N) = the increments of the current entries, z-score statistics x_mu, x_sd (d,)
    of every site (its variable's training mean and standard deviation), local maps P (n, d, 3) =
    (1, z, z^2) of the z-scored inputs."""
    X, cur = delay_embedding(Y, N, L)
    a, b = tsp, tsp + n
    Yd = (X[cur, a + 1:b + 1] - X[cur, a:b]).T
    site_var = np.repeat(np.arange(N), L)
    x_mu = X[cur, a:b].mean(axis=1)[site_var]
    x_sd = X[cur, a:b].std(axis=1)[site_var]
    Z = (X[:, a:b].T - x_mu) / x_sd
    return dict(N=N, k=L, warmup_pts=tsp, traintime_pts=n, x_lin=X, current_rows=cur,
                x_mu=x_mu, x_sd=x_sd, P=Z[..., None] ** np.arange(3), Yd=Yd)


def schedule(D, steps, batch_size, seed=0):
    """Mini-batch indices (steps, batch_size) of the SGD steps of one round: random
    permutations of the D inputs (torch generator seeded with ``seed``), consumed in order."""
    gen = torch.Generator().manual_seed(seed)
    perm, pos = torch.randperm(D, generator=gen), 0
    out = torch.empty(steps, batch_size, dtype=torch.long)
    for i in range(steps):
        if pos + batch_size > D:
            perm, pos = torch.randperm(D, generator=gen), 0
        out[i] = perm[pos:pos + batch_size]
        pos += batch_size
    return out


# ============================= construction ===================================
def pdf_cores(d):
    """Cores A (d, 3, chi, chi), chi = d + 2, bond order (0; 1 ... d; q): the construction at which the
    masked environment entries are the quadratic monomials."""
    chi, q = d + 2, d + 1
    A = np.zeros((d, 3, chi, chi))
    for s in range(d):
        b = s + 1
        A[s, 0] = np.eye(chi)
        A[s, 1, b, 0] = A[s, 1, 0, b] = 1.0
        A[s, 2, b, q] = 1.0
    return A


def cut_orders(N, L):
    """Cyclic site order of every output: the cut of variable i starts at its current entry
    (site i L)."""
    d = N * L
    return [[(i * L + r) % d for r in range(d)] for i in range(N)]


def mask_positions(order, d):
    """(rows, cols) of the entry of E that holds each monomial, for one cut:
    E_00, E_s0, E_sq, and E_st with s before t in ``order`` (else E_ts)."""
    q, pos = d + 1, {s: r for r, s in enumerate(order)}
    rc = []
    for m in monomials(d):
        if len(m) == 0:
            rc.append((0, 0))
        elif len(m) == 1:
            rc.append((m[0] + 1, 0))
        elif m[0] == m[1]:
            rc.append((m[0] + 1, q))
        else:
            s, t = m if pos[m[0]] < pos[m[1]] else m[::-1]
            rc.append((s + 1, t + 1))
    rows, cols = zip(*rc)
    return np.array(rows), np.array(cols)


def readout_map(prep, ng):
    """M (n_monomials, p): NG-RC's standardised columns as combinations of the masked
    z-monomials, F = e M.  Column j: NG-RC's raw monomial ``ng.cols[j]`` (a tuple of sites) with
    every entry written as x_s = mu_s + sd_s z_s and expanded,
        x_s     = mu_s + sd_s z_s
        x_s^2   = mu_s^2 + 2 mu_s sd_s z_s + sd_s^2 z_s^2
        x_s x_t = mu_s mu_t + sd_s mu_t z_s + mu_s sd_t z_t + sd_s sd_t z_s z_t,
    then centred and scaled with NG-RC's column statistics ``ng.feat_mu``, ``ng.feat_sd``."""
    d = prep["N"] * prep["k"]
    index = {m: j for j, m in enumerate(monomials(d))}
    mu_s, sd_s = prep["x_mu"], prep["x_sd"]
    K = np.zeros((len(index), len(ng.cols)))
    for j, sites_j in enumerate(ng.cols):
        e = {}
        for s in sites_j:
            e[s] = e.get(s, 0) + 1
        sites = sorted(e)
        for f in product(*(range(e[s] + 1) for s in sites)):
            c = 1.0
            for s, fs in zip(sites, f):
                c *= comb(e[s], fs) * mu_s[s] ** (e[s] - fs) * sd_s[s] ** fs
            K[index[tuple(s for s, fs in zip(sites, f) for _ in range(fs))], j] += c
    M = K / ng.feat_sd
    M[0] -= ng.feat_mu / ng.feat_sd
    return M


# ============================= the ring ========================================
def _blocks(C, N, L, mul):
    """Block matrices P_v (N, n, chi, chi) from the site matrices C (d, n, chi, chi)."""
    C = C.reshape((N, L) + tuple(C.shape[1:]))
    P = C[:, 0]
    for s in range(1, L):
        P = mul(P, C[:, s])
    return P


def _ring(P, mul, stack, cat):
    """E_i = S_i R_i (N, n, chi, chi) for every cut from the block matrices P."""
    N = P.shape[0]
    if N == 1:
        return P
    R = [P[0]]                                   # R_1 = P_0, R_i = R_{i-1} P_{i-1}
    for i in range(2, N):
        R.append(mul(R[-1], P[i - 1]))
    S = [P[N - 1]]                               # S_{N-1} = P_{N-1}, S_i = P_i S_{i+1}
    for i in range(N - 2, -1, -1):
        S.append(mul(P[i], S[-1]))
    S = S[::-1]                                  # S[i] = S_i
    return cat([S[0][None], mul(stack(S[1:]), stack(R))])


def _ring_doubling(P, mul):
    """E_i for every cut (as _ring) by cyclic doubling: with D_m[i] = P_i ... P_{i+m-1} (indices
    mod N), D_2m[i] = D_m[i] D_m[i+m], and E_i = D_N[i] assembled from the binary digits of N:
    floor(log2 N) + popcount(N) - 1 batched products over all cuts at once instead of ~3N
    sequential ones (fewer kernel launches on a GPU).  Same matrices up to round-off."""
    N = P.shape[0]
    roll = (lambda X, j: X.roll(-j, 0)) if torch.is_tensor(P) else (lambda X, j: np.roll(X, -j, axis=0))
    D, m, E, length, n = P, 1, None, 0, N
    while True:
        if n & 1:
            E = D if E is None else mul(E, roll(D, length))
            length += m
        n >>= 1
        if not n:
            return E
        D = mul(D, roll(D, m))
        m *= 2


class Model:
    """The ring of one training window: cut orders, mask positions, readout map M; environments,
    predictions and the free run.  ``prep``: ``prepare`` of the window (only N, k, x_mu, x_sd are
    needed to rebuild a stored model; the free run also needs x_lin, current_rows, warmup_pts,
    traintime_pts); ``ng``: its ``ngrc_path`` (cols, feat_mu, feat_sd)."""

    def __init__(self, prep, ng):
        self.N, self.L = prep["N"], prep["k"]
        self.d = self.N * self.L
        self.chi = self.d + 2
        self.prep = prep
        self.orders = cut_orders(self.N, self.L)
        self.masks = [mask_positions(o, self.d) for o in self.orders]
        self.M = readout_map(prep, ng)
        self.Ms = sp.csr_matrix(self.M)                          # <= 4 entries per column + row 0
        self.MsT = self.Ms.T.tocsr()
        self.flat = np.stack([r * self.chi + c for r, c in self.masks])   # (N, n_monomials)
        self.flat_t = torch.as_tensor(self.flat)

    # ---- environments ----
    def environments(self, A, P):
        """E_i (N, n, chi, chi) for the cores A (d, 3, chi, chi) and local maps P (n, d, 3)."""
        C = np.einsum("nsa,sabc->snbc", P, A)
        return _ring(_blocks(C, self.N, self.L, np.matmul), np.matmul, np.stack, np.concatenate)

    def torch_environments(self, A, P, doubling=False):
        C = torch.einsum("nsa,sabc->snbc", P, A)
        Pb = _blocks(C, self.N, self.L, torch.matmul)
        if doubling:
            return _ring_doubling(Pb, torch.matmul)
        return _ring(Pb, torch.matmul, torch.stack, torch.cat)

    def masked(self, E):
        """e_i (N, n, n_monomials): the masked entries of every E_i (torch)."""
        N, n = E.shape[:2]
        cache = self.__dict__.setdefault("_flat_on", {})
        if str(E.device) not in cache:
            cache[str(E.device)] = self.flat_t.to(E.device)
        return torch.gather(E.reshape(N, n, -1), 2, cache[str(E.device)][:, None, :].expand(N, n, -1))

    # ---- features and predictions ----
    def features(self, A, P):
        """F (N, n, p): per output, the masked entries mapped by M (NG-RC's standardised design at
        the start).  Forms every feature: for checks and small windows."""
        E = self.environments(A, P)
        n = P.shape[0]
        return np.stack([E[i].reshape(n, -1)[:, self.flat[i]] @ self.M for i in range(self.N)])

    def predict(self, F, B):
        """Increments (n, N) from the features F (N, n, p) and B (p, N)."""
        return np.einsum("inf,fi->ni", F, B)

    def W_of(self, B):
        """W (N, chi, chi) with Tr(B_i E_i) = <W_i, E_i> (numpy)."""
        W = np.zeros((self.N, self.chi * self.chi))
        Cm = self.Ms @ B                                         # (n_monomials, N): M b_i
        for i in range(self.N):
            W[i, self.flat[i]] = Cm[:, i]
        return W.reshape(self.N, self.chi, self.chi)

    def predict_E(self, E, W):
        """Increments (n, N) from the environments E (N, n, chi, chi) and W (N, chi, chi)."""
        if torch.is_tensor(E):
            return (E * W[:, None]).sum((-2, -1)).T
        return np.einsum("inab,iab->ni", E, W)

    def rollout(self, A, B, steps):
        """Free run (N, steps) from the last training input (point 0 = that input)."""
        pr, N, L = self.prep, self.N, self.L
        W = self.W_of(B)
        x = pr["x_lin"][:, pr["warmup_pts"] + pr["traintime_pts"] - 1].copy()
        heads = np.arange(N) * L
        out = np.full((N * L, steps), np.nan)
        out[:, 0] = x
        with np.errstate(over="ignore", invalid="ignore"):
            for t in range(steps - 1):
                z = (x - pr["x_mu"]) / pr["x_sd"]
                E = self.environments(A, (z[:, None] ** np.arange(3))[None])
                delta = np.einsum("iab,iab->i", E[:, 0], W)
                new = x.copy()
                for dl in range(L - 1, 0, -1):
                    new[heads + dl] = x[heads + dl - 1]
                new[heads] = x[heads] + delta
                if not np.all(np.isfinite(new)):
                    break
                out[:, t + 1] = x = new
        return out[pr["current_rows"]]

    def readout_matrices(self, B):
        """The sparse readout matrices B_i (N, chi, chi) with Tr(B_i E_i) = yhat_i."""
        out = np.zeros((self.N, self.chi, self.chi))
        for i, (r, c) in enumerate(self.masks):
            out[i, c, r] = self.M @ B[:, i]
        return out


# ============================= full passes (B-step, objective) =================
class _Passes:
    """Full passes over the training inputs in float64: the residual sum of squares, and the Gram
    matrices of the B-step.  Inputs in chunks of ``chunk``, ``n_par`` chunks at a time in threads
    (the Gram updates split over the outputs).  ``device``: everything on that device instead (one
    chunk at a time), returned to the CPU as numpy."""

    def __init__(self, model, pool, n_par, chunk, device=None):
        self.m, self.pool, self.n_par = model, pool, n_par
        self.dev = torch.device(device) if device is not None else None
        on = self.dev or torch.device("cpu")
        self.P = torch.as_tensor(model.prep["P"], dtype=torch.float64, device=on)
        self.Y = torch.as_tensor(model.prep["Yd"], dtype=torch.float64, device=on)
        D = self.P.shape[0]
        self.parts = [torch.arange(a, min(a + chunk, D), device=on) for a in range(0, D, chunk)]

    def _map(self, f, xs):
        return list(self.pool.map(f, xs)) if self.pool else [f(x) for x in xs]

    def rss(self, A, B):
        on = self.P.device
        A64 = torch.as_tensor(A, dtype=torch.float64, device=on)
        W = torch.as_tensor(self.m.W_of(B), dtype=torch.float64, device=on)

        def part(ix):
            with torch.no_grad():
                E = self.m.torch_environments(A64, self.P[ix])
                return float(((self.Y[ix] - self.m.predict_E(E, W)) ** 2).sum())
        return float(sum(self._map(part, self.parts)))

    def ridge(self, A, lam):
        """Exact ridge B (p, N) for the features of the cores A at lambda lam:
        b_i = (M^T G_i M + lam I)^-1 M^T h_i, G_i, h_i the Gram matrix and moment of e_i."""
        if self.dev is not None:
            return self._ridge_device(A, lam)
        m, N = self.m, self.m.N
        p = m.flat.shape[1]
        A64 = torch.as_tensor(A, dtype=torch.float64)
        G = torch.zeros(N, p, p, dtype=torch.float64)
        h = torch.zeros(N, p, dtype=torch.float64)
        outs = [list(range(N))[j::max(1, self.n_par)] for j in range(max(1, self.n_par))]

        def masked(ix):
            with torch.no_grad():
                return m.masked(m.torch_environments(A64, self.P[ix]))

        for g in range(0, len(self.parts), max(1, self.n_par)):
            ixs = self.parts[g:g + max(1, self.n_par)]
            e = torch.cat(self._map(masked, ixs), dim=1)            # (N, c, p)
            y = self.Y[torch.cat(ixs)]

            def update(js, e=e, y=y):
                for i in js:
                    G[i].addmm_(e[i].T, e[i])
                    h[i].add_(e[i].T @ y[:, i])
            self._map(update, [o for o in outs if o])

        MsT, eye = m.MsT, lam * np.eye(m.M.shape[1])

        def solve(i):
            GF = MsT @ (MsT @ G[i].numpy()).T                         # M^T G_i M (G_i symmetric)
            return np.linalg.solve(GF + eye, MsT @ h[i].numpy())
        return np.stack(self._map(solve, range(N)), axis=1)

    def _ridge_device(self, A, lam):
        """ridge() on the device: G_i, h_i as batched products over the outputs, then M^T G_i M
        (dense M) and the solve, one output at a time."""
        m, N, dev = self.m, self.m.N, self.dev
        p = m.flat.shape[1]
        A64 = torch.as_tensor(A, dtype=torch.float64, device=dev)
        G = torch.zeros(N, p, p, dtype=torch.float64, device=dev)
        h = torch.zeros(N, p, dtype=torch.float64, device=dev)
        with torch.no_grad():
            for ix in self.parts:
                e = m.masked(m.torch_environments(A64, self.P[ix]))      # (N, c, p)
                G.baddbmm_(e.transpose(1, 2), e)
                h += torch.einsum("ncp,cn->np", e, self.Y[ix])
                del e
            cache = m.__dict__.setdefault("_M_dev", {})
            if str(dev) not in cache:
                cache[str(dev)] = torch.as_tensor(m.M, dtype=torch.float64, device=dev)
            Mt = cache[str(dev)]
            eye = lam * torch.eye(Mt.shape[1], dtype=torch.float64, device=dev)
            out = torch.empty(Mt.shape[1], N, dtype=torch.float64, device=dev)
            for i in range(N):
                GF = Mt.T @ (G[i] @ Mt)
                try:
                    out[:, i] = torch.linalg.solve(GF + eye, Mt.T @ h[i])
                except (NotImplementedError, RuntimeError):     # no solver on this device: CPU
                    out[:, i] = torch.linalg.solve((GF + eye).cpu(), (Mt.T @ h[i]).cpu()).to(dev)
        return out.cpu().numpy()


def mse(model, A, B):
    """Training mean squared one-step error (over the inputs and the outputs) of (A, B)."""
    return _Passes(model, None, 1, 256).rss(A, B) / model.prep["Yd"].size


def ridge_check(model, A, B_ref, lam, device=None):
    """The B-step at the cores A and lambda ``lam`` against a reference readout B_ref (p, N): at the construction
    cores and NG-RC's validated lambda, B_ref = NG-RC's readout W^T, and TN-NG-RC trains on NG-RC's own
    objective with NG-RC's ridge.  Returns the relative differences of the readouts (max |B - B_ref| /
    max |B_ref|) and of the objectives (J(B) - J(B_ref)) / J(B_ref).  At a near-zero ridge the readout is
    ill-determined (different exact solvers differ along nearly flat directions) while the objectives
    agree; J(B) <= J(B_ref) up to round-off, B being the minimiser.  On the CPU or on ``device``."""
    dev = device if device is not None and torch.device(device).type == "cuda" else None
    per = 7 * model.N * model.chi ** 2 * 8
    chunk = int(np.clip(2e9 / per, 16, 4096)) if dev else int(np.clip(4e8 / per, 8, 256))
    passes = _Passes(model, None, 1, chunk, dev)
    B = passes.ridge(A, lam)
    J = lambda B_: passes.rss(A, B_) + lam * float((B_ ** 2).sum())
    J_ref = J(B_ref)
    return dict(ridge_B=float(np.abs(B - B_ref).max() / np.abs(B_ref).max()), ridge_J=float((J(B) - J_ref) / J_ref))


# ============================= training ========================================
def train_alternating(model, A0, B0, lam, sgd_steps=100, lr0=1e-5, momentum=0.9, clip=1.0,
                      batch_size=256, max_rounds=1500, tol=1e-3, patience=10, grow=1.5,
                      shrink=0.5, lr_min=1e-9, lr_max=1e-2, snap_rounds=(), seed=0,
                      log_every=0, tag="", deadline=None, dtype=torch.float32, n_par=1,
                      chunk=None, device=None, doubling=None, pass_cpu=False):
    """Train the cores A and the readout B from (A0, B0) at lambda ``lam``: rounds of ``sgd_steps``
    SGD steps on A with B fixed (in ``dtype``; mini-batches of ``batch_size`` inputs, or all of them if there
    are fewer, from ``schedule(.., seed + round)``),
    then B = the exact ridge solution (float64); a round that raises J is undone and the step size
    halves, else it grows by ``grow``; stop when the best J improves by less than ``tol`` over
    ``patience`` rounds, if the step size falls below ``lr_min``, after ``max_rounds``, or after
    the round that passes ``deadline`` (a time.time() value).

    ``n_par`` > 1 (CPU): every mini-batch is split into n_par chunks whose gradients run in threads,
    and so are the full passes (set torch's intra-op threads to 1).  ``chunk``: inputs per pass
    chunk.  ``device`` (e.g. "cuda:0"): the A-step and the full passes on that device (float64
    there; ``pass_cpu`` keeps the passes on the CPU, for GPUs with little float64); "mps" (no
    float64): the A-step there, the passes on the CPU.  ``doubling``: environments of the A-step by
    cyclic doubling (default: on a GPU).

    Returns dict(A, B, J0, J, rounds, converged, why, hist (round, lr, kept, J), snaps
    {round: (A, B)}, sec {A, B, J: seconds})."""
    per = 7 * model.N * model.chi ** 2 * 8                     # bytes of products per input
    dev = torch.device(device) if device is not None else torch.device("cpu")
    pass_dev = None if dev.type in ("cpu", "mps") or pass_cpu else device
    if chunk is None:
        chunk = int(np.clip(4e8 / per, 8, 64)) if pass_dev is None else int(np.clip(2e9 / per, 16, 4096))
    P, Yd = model.prep["P"], model.prep["Yd"]
    D = P.shape[0]
    Pt, Yt = torch.as_tensor(P, dtype=dtype, device=dev), torch.as_tensor(Yd, dtype=dtype, device=dev)
    pool = ThreadPoolExecutor(n_par) if n_par > 1 and pass_dev is None else None
    apool = pool if dev.type == "cpu" else None                # threads for the A-step: CPU only
    full = _Passes(model, pool, n_par, chunk, pass_dev)
    dbl = (dev.type in ("cuda", "mps")) if doubling is None else bool(doubling)
    A, B = np.array(A0, dtype=float), np.array(B0, dtype=float)
    J = (full.rss(A, B) + lam * (B ** 2).sum()) / D
    J0, lr = J, lr0
    hist, snaps, best, why = [(0, 0.0, True, J)], {0: (A.copy(), B.copy())}, [J], "max_rounds"
    sec = {"A": 0.0, "B": 0.0, "J": 0.0}
    for r in range(1, max_rounds + 1):
        t0 = time.time()
        At = torch.tensor(A, dtype=dtype, device=dev, requires_grad=True)
        Wt = torch.as_tensor(model.W_of(B), dtype=dtype, device=dev)
        opt = torch.optim.SGD([At], lr=lr, momentum=momentum, nesterov=momentum > 0)
        S = schedule(D, sgd_steps, min(batch_size, D), seed + r).to(dev)      # all D inputs if D < batch_size
        for it in range(sgd_steps):
            idx = S[it]
            opt.zero_grad()

            def chunk_grad(ci, At=At, Wt=Wt, n=len(idx), J=J):
                R = Yt[ci] - model.predict_E(model.torch_environments(At, Pt[ci], doubling=dbl), Wt)
                return torch.autograd.grad((R ** 2).sum() / n / J, At)[0]
            At.grad = sum(apool.map(chunk_grad, idx.chunk(n_par))) if apool else chunk_grad(idx)
            with torch.no_grad():
                At.grad.mul_((clip / (At.grad.norm() + 1e-6)).clamp(max=1.0))
            opt.step()
        A_new = At.detach().cpu().double().numpy().copy()
        t1 = time.time()
        B_new = full.ridge(A_new, lam)
        t2 = time.time()
        J_new = (full.rss(A_new, B_new) + lam * (B_new ** 2).sum()) / D
        sec["A"] += t1 - t0
        sec["B"] += t2 - t1
        sec["J"] += time.time() - t2
        ok = bool(np.isfinite(J_new) and J_new < J)
        if ok:
            A, B, J = A_new, B_new, J_new
            lr = min(lr * grow, lr_max)
        else:
            lr *= shrink
        hist.append((r, lr, ok, J_new if np.isfinite(J_new) else np.inf))
        best.append(J)
        if r in snap_rounds:
            snaps[r] = (A.copy(), B.copy())
        if log_every and r % log_every == 0:
            print(f"{tag} round {r}: J/J0 {J / J0:.4f}, lr {lr:.1e}, "
                  f"{sum(1 for h in hist[1:] if not h[2])} undone, "
                  f"{(time.time() - t0):.1f} s/round", flush=True)
        if lr < lr_min:
            why = "lr_min"
            break
        if r >= patience and best[-1 - patience] - J < tol * best[-1 - patience]:
            why = "tol"
            break
        if deadline is not None and time.time() > deadline:
            why = "time"
            break
    if pool:
        pool.shutdown()
    return dict(A=A, B=B, J0=J0, J=J, rounds=r, converged=why in ("tol", "lr_min"), why=why,
                hist=np.array(hist, dtype=float), snaps=snaps,
                sec={k: round(v, 1) for k, v in sec.items()})


# ============================= self-test =======================================
def selftest(N=3, L=3, n=400, seed=0, device=None):
    """On a random trajectory: (1) at the construction cores (``pdf_cores``) the masked entries are the z-monomials and
    TN-NG-RC equals NG-RC (features, increments, free run); (2) for random cores the ring
    environments equal the direct products of the site matrices, the B-step equals the ridge on
    the formed features and <W_i, E_i> = Tr(B_i E_i); (3) a few training rounds lower J; with
    ``device``, the same rounds there.  Returns True if all hold."""
    rng = np.random.default_rng(seed)
    Y = np.cumsum(rng.standard_normal((n + L + 60, N)), axis=0) * 0.1 + rng.standard_normal(N)
    tsp, m = L + 5, n
    X, _ = delay_embedding(Y, N, L)
    ng = ngrc_path(X, N, L, tsp, tsp + m, 40)
    pred_ng = ng(1e-6)
    prep = prepare(Y, N, L, tsp, m)
    model = Model(prep, ng)
    d, P = model.d, prep["P"]
    A0, B0 = pdf_cores(d), ng.last_W.T.copy()
    E0 = model.environments(A0, P)
    z = (X[:, tsp:tsp + m].T - prep["x_mu"]) / prep["x_sd"]
    mono = np.stack([np.prod(z[:, list(c)], axis=1) if c else np.ones(m) for c in monomials(d)], 1)
    run = model.rollout(A0, B0, 40)
    fin = np.isfinite(pred_ng).all(0) & (np.abs(pred_ng) < 1e3).all(0)      # while NG-RC stays bounded
    n_fin = int(np.argmin(fin)) if not fin.all() else fin.size
    err = dict(monomials=max(np.abs(E0[i].reshape(m, -1)[:, model.flat[i]] - mono).max() for i in range(N)),
               features=np.abs(model.features(A0, P) - ng.F[None]).max(),
               increments=np.abs(model.predict_E(E0, model.W_of(B0)) - ng.F @ B0).max(),
               free_run=np.abs(run[:, :n_fin] - pred_ng[:, :n_fin]).max() / max(1.0, np.abs(pred_ng[:, :n_fin]).max()))
    A = A0 + 0.01 * rng.standard_normal(A0.shape)
    C = np.einsum("nsa,sabc->snbc", P, A)
    direct = []
    for order in model.orders:
        E = np.broadcast_to(np.eye(model.chi), (m, model.chi, model.chi)).copy()
        for s in order:
            E = E @ C[s]
        direct.append(E)
    E = model.environments(A, P)
    F = model.features(A, P)
    lam = 1e-6 * ng.norm
    B_ref = np.stack([np.linalg.solve(F[i].T @ F[i] + lam * np.eye(F.shape[2]), F[i].T @ prep["Yd"][:, i])
                      for i in range(N)], axis=1)
    B = _Passes(model, None, 1, 64).ridge(A, lam)
    inc_tr = np.einsum("ibc,incb->ni", model.readout_matrices(B), E)
    err.update(ring=np.abs(E - np.stack(direct)).max() / np.abs(E).max(),
               ring_doubling=np.abs(_ring_doubling(_blocks(C, N, L, np.matmul), np.matmul) - E).max()
               / np.abs(E).max(),
               ridge=np.abs(B - B_ref).max() / np.abs(B_ref).max(),
               trace=np.abs(inc_tr - model.predict(F, B)).max())
    tr = train_alternating(model, A0, B0, lam, sgd_steps=10, lr0=1e-4, max_rounds=3, batch_size=64,
                           dtype=torch.float64)
    ok = (err["monomials"] < 1e-12 and err["features"] < 1e-10 and err["increments"] < 1e-10
          and err["free_run"] < 1e-8 and err["ring"] < 1e-12 and err["ring_doubling"] < 1e-12
          and err["ridge"] < 1e-6 and err["trace"] < 1e-10 and tr["J"] < tr["J0"])
    print(f"  tnngrc_model selftest (N = {N}, L = {L}): " + ", ".join(f"{k} {v:.1e}" for k, v in err.items())
          + f"; 3 rounds J/J0 {tr['J'] / tr['J0']:.4f}")
    if device is not None:
        td = train_alternating(model, A0, B0, lam, sgd_steps=10, lr0=1e-4, max_rounds=3, batch_size=64,
                               dtype=torch.float64, device=device)
        dJ = max(abs(x - y) / x for x, y in zip(tr["hist"][:, 3], td["hist"][:, 3]))
        print(f"  device {device} = CPU (3 rounds, float64): J path {dJ:.1e}")
        ok &= dJ < 1e-5                     # another order of the sums: round-off, amplified by the SGD
    return bool(ok)
