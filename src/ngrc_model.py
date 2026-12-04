"""
NG-RC: the next-generation reservoir computers that TN-NG-RC is compared with (and, for Lorenz 63 and
the double scroll, started from).  A polynomial library of the input window and a linear readout
fitted by ridge regression.

Lorenz 63 and double scroll (increment target, numpy):
  ``ngrc_path``   the quadratic library of the variable-major delay window (``delay_embedding``): the
                  constant, the d entries, their squares and pairwise products (``monomials``), every
                  column standardised; the readout for any relative ridge from one eigendecomposition
                  (``ridge_path``).  TN-NG-RC (tnngrc_model.py) starts exactly at this model.
  ``cubic_path``  the double scroll's odd cubic library (Gauthier et al. 2021, Eq. 10): the entries and
                  all their cubic monomials, no constant, no quadratic terms; ridge in the dual form.

Lorenz 96 (velocity target, torch):
  ``Library``     the quadratic library of the standardised input, primal or dual eigen-solve.
  ``KLib``        the same model in its dual kernel form, for fewer states than columns: the S x p
                  library is never stored.  ``make_lib`` picks one of the two.
"""
import numpy as np
import torch


# ============================= delay window ====================================
def delay_embedding(Y, N, L):
    """Variable-major window (N L, T) of the trajectory Y (T, N): row var L + delay holds that
    variable's x_{t - delay} (zero before the start); and the rows of the current entries."""
    T = Y.shape[0]
    X = np.zeros((N * L, T))
    for var in range(N):
        for delay in range(L):
            X[var * L + delay, delay:] = Y[:T - delay, var]
    return X, list(range(0, N * L, L))


# ============================= quadratic NG-RC (Lorenz 63, double scroll) =====
def monomials(d):
    """The quadratic library as sorted site tuples: (), (s,), (s, s), (s, t) s < t."""
    return ([()] + [(s,) for s in range(d)] + [(s, s) for s in range(d)]
            + [(s, t) for s in range(d) for t in range(s + 1, d)])


def ridge_path(F, Y):
    """lambda -> ridge readout (N, p) for the design F (p, n) (features in rows) and the targets
    Y (N, n), from one eigendecomposition (primal if p <= n, else dual)."""
    p, n = F.shape
    if p <= n:
        w, Q = np.linalg.eigh(F @ F.T)
        QB = Q.T @ (F @ Y.T)
        return lambda lam: (Q @ (QB / (w + lam)[:, None])).T
    w, Q = np.linalg.eigh(F.T @ F)
    Yq = Y @ Q
    return lambda lam: ((Yq / (w + lam)) @ Q.T) @ F.T


def ngrc_path(X, N, L, fs, fe, steps):
    """NG-RC on the quadratic library of the variable-major window X (N L, T), fitted on the pairs
    [fs, fe).  Columns in the order of ``monomials`` (constant, entries, squares, products), each
    standardised (the constant left at 1).  ``rollout(beta)`` solves the readout at relative ridge
    beta and runs ``steps`` points from X[:, fe - 1] (point 0 = that input), (N, steps).
    Attributes: cols, feat_mu, feat_sd, F (n, p, standardised), Yd (n, N), norm, last_W (N, p)
    after a call."""
    d = X.shape[0]
    cols = monomials(d)
    pa, pb = np.array([c for c in cols if len(c) == 2]).T

    def feats(Xc):
        return np.concatenate([np.ones((1, Xc.shape[1])), Xc, Xc[pa] * Xc[pb]])

    F = feats(X[:, fs:fe])
    mu, sd = F.mean(1), F.std(1)
    mu[0], sd[0] = 0.0, 1.0
    sd[sd < 1e-12] = 1.0
    F -= mu[:, None]
    F /= sd[:, None]
    h = np.arange(N) * L
    Y = X[h, fs + 1:fe + 1] - X[h, fs:fe]
    norm = float(np.sum(F ** 2) / F.shape[0])                          # trace(F F^T) / p
    W_of = ridge_path(F, Y)
    x0 = X[:, fe - 1].copy()

    def rollout(beta):
        W = rollout.last_W = W_of(float(beta) * norm)                   # (N, p)
        out = np.full((N, steps), np.nan)
        x = x0.copy()
        out[:, 0] = x[h]
        with np.errstate(over="ignore", invalid="ignore"):
            for t in range(steps - 1):
                f = (feats(x[:, None])[:, 0] - mu) / sd
                new = x.copy()
                for dl in range(L - 1, 0, -1):
                    new[h + dl] = x[h + dl - 1]
                new[h] = x[h] + W @ f
                if not np.all(np.isfinite(new)):
                    break
                x = new
                out[:, t + 1] = x[h]
        return out

    rollout.cols, rollout.feat_mu, rollout.feat_sd = cols, mu, sd
    rollout.F, rollout.Yd, rollout.norm = F.T, Y.T, norm
    return rollout


# ============================= odd cubic NG-RC (double scroll) =================
def cubic_index(d):
    i, j, l = np.array([(a, b, c) for a in range(d) for b in range(a, d) for c in range(b, d)]).T
    return i, j, l


def cubic_path(X, N, L, fs, fe, steps):
    """Odd cubic NG-RC fitted on the pairs [fs, fe) of the window X (3L, T); rollout(beta) runs
    `steps` points from X[:, fe - 1] (the contract of ngrc_path)."""
    d = X.shape[0]
    ia, ib, ic = cubic_index(d)

    def feats(Xc):
        return np.concatenate([Xc, Xc[ia] * Xc[ib] * Xc[ic]])

    F = feats(X[:, fs:fe])
    sd = F.std(1)
    sd[sd < 1e-12] = 1.0
    Fs = F / sd[:, None]
    h = np.arange(N) * L
    Y = X[h, fs + 1:fe + 1] - X[h, fs:fe]
    norm = float(np.sum(Fs ** 2) / Fs.shape[0])                    # trace(F F^T) / p
    s, U = np.linalg.eigh(Fs.T @ Fs)                               # dual: kernel of the n fit pairs
    YU, Q = Y @ U, U.T @ Fs.T                                       # (3, n), (n, p)
    x0 = X[:, fe - 1].copy()

    def rollout(beta):
        W = rollout.last_W = (YU / (s + float(beta) * norm)) @ Q    # = Y (K + lam I)^-1 Fs^T, (3, p)
        out = np.full((N, steps), np.nan)
        x = x0.copy()
        out[:, 0] = x[h]
        with np.errstate(over="ignore", invalid="ignore"):
            for t in range(steps - 1):
                f = feats(x[:, None])[:, 0] / sd
                new = x.copy()
                for dl in range(L - 1, 0, -1):
                    new[h + dl] = x[h + dl - 1]
                new[h] = x[h] + W @ f
                if not np.all(np.isfinite(new)):
                    break
                x = new
                out[:, t + 1] = x[h]
        return out

    rollout.n_features = Fs.shape[0]
    return rollout


# ============================= quadratic NG-RC on the velocity (Lorenz 96) =====
def p_lib(N):
    """Columns of the quadratic library: 1 + N + N (N + 1) / 2."""
    return 1 + N + N * (N + 1) // 2


class Library:
    """Quadratic NG-RC on the derivative: features (1, z, z_a z_b), z the standardised state,
    columns standardised on the fit states; the ridge solution for any relative ridge beta from one
    eigendecomposition (primal for S >= p, dual for S < p), lambda = beta ||F||^2 / p."""

    def __init__(self, N, mu, sd, dev):
        self.N, self.mu, self.sd, self.dev = N, float(mu), float(sd), dev
        ia, ib = np.triu_indices(N)
        self.ia = torch.as_tensor(ia, device=dev)
        self.ib = torch.as_tensor(ib, device=dev)
        self.p = p_lib(N)

    def raw(self, z):
        return torch.cat([z, z[..., self.ia] * z[..., self.ib]], -1)

    def feats(self, x):
        z = (x - self.mu) / self.sd
        f = (self.raw(z) - self.fmu) / self.fsd
        return torch.cat([torch.ones_like(f[..., :1]), f], -1)

    def fit(self, X, Yt):
        F = self.raw((X - self.mu) / self.sd)
        self.fmu = F.mean(0)
        sd = F.std(0)
        self.fsd = torch.where(sd > 1e-12, sd, torch.ones_like(sd))
        Fs = torch.cat([torch.ones_like(F[:, :1]), (F - self.fmu) / self.fsd], 1)
        self.norm = float((Fs ** 2).sum()) / self.p
        self.S = len(Fs)
        if self.S >= self.p:
            ev, V = torch.linalg.eigh(Fs.T @ Fs)
            self.mode, self.ev, self.V = "primal", ev.clamp_min(0), V
            self.VtFtY = V.T @ (Fs.T @ Yt)
        else:
            ev, U = torch.linalg.eigh(Fs @ Fs.T)
            self.mode, self.ev = "dual", ev.clamp_min(0)
            self.UtY, self.UtF = U.T @ Yt, U.T @ Fs
        return self

    def W(self, beta):
        lam = beta * self.norm
        if self.mode == "primal":
            return (self.V @ (self.VtFtY / (self.ev + lam)[:, None])).T
        return (self.UtY / (self.ev + lam)[:, None]).T @ self.UtF

    def field(self, x, W):
        if W.dim() == 2 and x.dim() == 2 and x.shape[0] * self.p > 2.5e7:      # rows of the library in chunks
            n = max(1, int(2.5e7 // self.p))
            return torch.cat([self.feats(x[i: i + n]) @ W.T for i in range(0, x.shape[0], n)])
        f = self.feats(x)
        if W.dim() == 2:
            return f @ W.T
        return torch.einsum("knp,kp->kn", W, f)


class KLib:
    """Library's model in its dual form, for S < p: the same standardised columns (the constant, the D
    entries z_a of the standardised u, the products z_a z_b, a <= b, each centred and scaled by its mean
    and standard deviation on the fit states), the same ridge (lambda = beta ||F||^2 / p), but the S x p
    library is never stored.  Gram K = F F^T by chunks of columns; a prediction is f(u) = kappa(u)^T alpha,
    alpha = (K + lambda)^-1 Y, with kappa(u) = F phi(u) in closed form from the training moments:
    kappa = 1 + lin + sum_{a<=b} w_ab q_a q_b - c(u) - c(v) + c0 (q = z(u) * z(v), w = 1 / sd^2), O(S D^2)."""

    def __init__(self, D, mu, sd, dev):
        self.D, self.mu, self.sd, self.dev = D, float(mu), float(sd), dev
        self.p = p_lib(D)

    def fit(self, U, Yt):
        z = (U - self.mu) / self.sd
        S, D = z.shape
        m1 = z.mean(0)
        s1 = z.std(0)
        s1 = torch.where(s1 > 1e-12, s1, torch.ones_like(s1))
        M = z.T @ z / S
        z2 = z * z
        V2 = ((z2.T @ z2) - S * M * M) / (S - 1)
        s2 = V2.clamp_min(0).sqrt()
        s2 = torch.where(s2 > 1e-12, s2, torch.ones_like(s2))
        up = torch.ones(D, D, dtype=torch.bool, device=z.device).triu()
        w = torch.where(up, 1.0 / s2 ** 2, torch.zeros_like(s2))
        self.G = (w + w.T) / 2
        wm = w * M
        self.H = (wm + wm.T) / 2
        self.c0 = float((wm * M).sum())
        self.z, self.m1, self.s1 = z, m1, s1
        self.Zt = (z - m1) / s1
        self.cz = ((z @ self.H) * z).sum(-1)
        K = 1.0 + self.Zt @ self.Zt.T
        ia, ib = torch.triu_indices(D, D, device=z.device)
        n = max(1, int(2.5e8 // S))
        for i in range(0, len(ia), n):
            a, b = ia[i: i + n], ib[i: i + n]
            Fc = (z[:, a] * z[:, b] - M[a, b]) / s2[a, b]
            K += Fc @ Fc.T
        self.norm = float(K.diagonal().sum()) / self.p
        ev, Uv = torch.linalg.eigh(K)
        self.mode, self.S = "dual-kernel", S
        self.ev, self.U, self.UtY = ev.clamp_min(0), Uv, Uv.T @ Yt
        return self

    def W(self, beta):
        """alpha (S, N) of the relative ridge beta."""
        lam = beta * self.norm
        return self.U @ (self.UtY / (self.ev + lam)[:, None])

    def kappa(self, u):
        zq = (u - self.mu) / self.sd
        lin = ((zq - self.m1) / self.s1) @ self.Zt.T
        Qp = zq[:, None, :] * self.z[None]
        quad = ((Qp @ self.G) * Qp).sum(-1)
        cq = ((zq @ self.H) * zq).sum(-1)
        return 1.0 + lin + quad - cq[:, None] - self.cz[None] + self.c0

    def field(self, u, W):
        n = max(1, int(5e7 // (self.S * self.D)))
        out = []
        for i in range(0, u.shape[0], n):
            k = self.kappa(u[i: i + n])
            out.append(k @ W if W.dim() == 2 else torch.einsum("bs,bsn->bn", k, W[i: i + n]))
        return torch.cat(out)


def make_lib(U, Yt, mu, sd, dev):
    D = U.shape[1]
    if len(U) >= p_lib(D):
        return Library(D, mu, sd, dev).fit(U, Yt)
    return KLib(D, mu, sd, dev).fit(U, Yt)
