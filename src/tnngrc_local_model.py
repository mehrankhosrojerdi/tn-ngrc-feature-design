"""
TN-NG-RC from a local start (Lorenz 96): rings of tensor cores trained jointly with their readout by
geodesic Levenberg-Marquardt, for systems where NG-RC is out of reach and TN-NG-RC cannot start from it.

Local map (1, z) per site.  Every core starts as a small local map, A^(0) = I with A^(0)[0, 0] = 0 and
A^(1)[0, 1] = 1 (and A^(0)[3, 3] = 0, A^(1)[2, 3] = 1), plus Gaussian noise NOISE x min(1, NOISE_N / sites);
the readout starts as the least-squares fit to the start cores or at random (chosen by the driver).

  ``Ring``    one site per variable (no delays): one core and one readout for all sites (shared, the
              uniform ring) or one of each per site; closed-form Jacobians (pairwise, and an O(N) sweep).
  ``DRing``   the uniform ring with delays: one site per (variable, delay), variable-major, one core per
              delay slot shared by all variables, one readout: (k + 1) 2 chi^2 + chi^2 parameters at any N.
  ``NURing``  the non-uniform ring with delays: every site its own core, every output its own readout.
  ``lm``      Levenberg-Marquardt on all parameters with geodesic acceleration (Transtrum and Sethna
              2012), checkpoints every CKPT_EVERY iterations; a dual step for more parameters than
              residuals.
"""
import os
import time

import numpy as np
import torch

LOCAL_M = 2                     # local map (1, z) (3: (1, z, z^2))
NOISE = 0.05                    # noise on the local start, up to NOISE_N sites
NOISE_N = 32                    # above it NOISE x NOISE_N / sites: the products around the ring grow ~ exp(sites x noise)
JAC_SCAN_N = 64                 # the shared ring's Jacobian by the O(N) sweep above this N
CKPT_EVERY = 100                # LM checkpoints
LM_SET = dict(lam0=1e-3, h=0.1, accel=0.75, up=4.0, down=3.0, lam_min=1e-15, lam_max=1e10)


# ============================= the ring without delays ========================
def local_feats(z, m):
    one = torch.ones_like(z)
    return torch.stack([one, z, z * z] if m == 3 else [one, z], -1)


def _scan_pre(C):
    """Inclusive prefix products along the site axis: P[k] = C_0 ... C_k."""
    P, n, d = C, C.shape[-3], 1
    while d < n:
        P = torch.cat([P[..., :d, :, :], P[..., :-d, :, :] @ P[..., d:, :, :]], -3)
        d *= 2
    return P


def _scan_suf(C):
    """Inclusive suffix products along the site axis: S[k] = C_k ... C_{n-1}."""
    Sx, n, d = C, C.shape[-3], 1
    while d < n:
        Sx = torch.cat([Sx[..., :-d, :, :] @ Sx[..., d:, :, :], Sx[..., n - d:, :, :]], -3)
        d *= 2
    return Sx


def site_mats(A, z, m):
    """C[..., s] = sum_a phi_a(z_s) A_s^(a); A (Ns, m, chi, chi) or batched (K, Ns, m, chi, chi)."""
    N, Phi = z.shape[-1], local_feats(z, m)
    if A.dim() == 4:
        return torch.einsum("...nm,nmrc->...nrc", Phi, A.expand(N, -1, -1, -1))
    return torch.einsum("knm,knmrc->knrc", Phi, A.expand(-1, N, -1, -1, -1))


def ring_envs(A, z, m):
    """E_i = C_i C_{i+1} ... C_{i-1}, the ring opened in front of block i: (..., N, chi, chi)."""
    C = site_mats(A, z, m)
    chi = C.shape[-1]
    eye = torch.eye(chi, dtype=C.dtype, device=C.device).expand(*C.shape[:-3], 1, chi, chi)
    pre = torch.cat([eye, _scan_pre(C)[..., :-1, :, :]], -3)          # C_0 ... C_{i-1}
    return _scan_suf(C) @ pre


def ring_out(A, B, z, m):
    """y_i = Tr(B_i E_i); B (No, chi, chi) or batched (K, No, chi, chi), No = 1 (shared) or N."""
    return (B.transpose(-1, -2) * ring_envs(A, z, m)).sum((-1, -2))


class Ring:
    """Ring of N blocks (one per variable), bond dimension chi, local map of m functions; shared:
    one core and one readout for all sites, else one of each per site.  The parameter vector holds
    the cores (Ns, m, chi, chi), then the readouts (No, chi, chi)."""

    def __init__(self, N, chi, shared, m=LOCAL_M, dev=None):
        self.N, self.chi, self.shared, self.m, self.dev = N, chi, shared, m, dev
        self.ns = 1 if shared else N
        self.nA = self.ns * m * chi * chi
        self.P = self.nA + self.ns * chi * chi

    def unpack(self, th):
        return (th[: self.nA].view(self.ns, self.m, self.chi, self.chi),
                th[self.nA:].view(self.ns, self.chi, self.chi))

    def unpack_k(self, ths):
        K = ths.shape[0]
        return (ths[:, : self.nA].view(K, self.ns, self.m, self.chi, self.chi),
                ths[:, self.nA:].view(K, self.ns, self.chi, self.chi))

    def forward(self, th, z):
        A, B = self.unpack(th)
        return ring_out(A, B, z, self.m)

    def field(self, th, mu, sd):
        A, B = self.unpack(th)
        return lambda x: ring_out(A, B, (x - mu) / sd, self.m)

    def field_k(self, ths, mu, sd):
        A, B = self.unpack_k(ths)
        return lambda x: ring_out(A, B, (x - mu) / sd, self.m)

    def local_start(self, gen):
        """A0 = I with A0[0,0] = 0, A1[0,1] = 1 (and A0[3,3] = 0, A1[2,3] = 1), plus noise: the
        ring opened at block i then holds z_i and z_{i-1} linearly."""
        chi, m = self.chi, self.m
        A = torch.zeros(self.ns, m, chi, chi, dtype=torch.float64)
        A[:, 0] = torch.eye(chi, dtype=torch.float64)
        A[:, 0, 0, 0], A[:, 1, 0, 1] = 0.0, 1.0
        if chi >= 4:
            A[:, 0, 3, 3], A[:, 1, 2, 3] = 0.0, 1.0
        A += NOISE * min(1.0, NOISE_N / self.N) * torch.randn(A.shape, generator=gen, dtype=torch.float64)
        return A.to(self.dev)

    def readout(self, A, z, y):
        """Least-squares readouts for the cores A (minimum norm if underdetermined)."""
        X = ring_envs(A, z, self.m).transpose(-1, -2).reshape(*z.shape, -1)    # dy_i/dB_i[c, r] = E_i[r, c]
        if self.shared:
            return (torch.linalg.pinv(X.reshape(-1, X.shape[-1])) @ y.reshape(-1)).view(1, self.chi, self.chi)
        b = torch.linalg.pinv(X.transpose(0, 1)) @ y.T[:, :, None]                  # (N, chi^2, 1)
        return b.view(self.N, self.chi, self.chi)

    def pack(self, A, B):
        return torch.cat([A.reshape(-1), B.reshape(-1)])

    def jacobian(self, th, z, mem=1.5e9):
        """y (S, N) and the Jacobian (S N, P), rows s N + i: for the shared ring above N = JAC_SCAN_N by
        the O(N) sweep (jacobian_sweep), else by the pairwise closed form (jacobian_pairs)."""
        if self.shared and self.N > JAC_SCAN_N:
            return self.jacobian_sweep(th, z)
        return self.jacobian_pairs(th, z, mem)

    def jacobian_sweep(self, th, z, mem=4e9):
        """Shared ring: y (S, N) and the Jacobian (S N, P) from the derivatives of the prefix products
        Pre_k = C_0 ... C_k and suffix products Suf_k = C_k ... C_{N-1} (E_i = Suf_i Pre_{i-1}), carried
        along the ring in one sweep each way: dPre_k = dPre_{k-1} C_k + Pre_{k-1} dC_k, dSuf_k = C_k dSuf_{k+1}
        + dC_k Suf_{k+1}, dy_i = Tr(B Suf_i dPre_{i-1}) + Tr(Pre_{i-1} B dSuf_i), with dC_k / dA^(a)[r, c] =
        phi_a(z_k) e_r e_c^T.  O(N chi^3 P) per sample instead of the O(N^2 chi^3) of jacobian_pairs."""
        A, B = self.unpack(th)
        S, N = z.shape
        chi, m = self.chi, self.m
        nA = m * chi * chi
        Bm, dt, dev = B[0], th.dtype, th.device
        eye = torch.eye(chi, dtype=dt, device=dev)
        chunk = max(1, int(mem // (8 * 16 * N * chi * chi)))
        ys, Js = [], []
        for s0 in range(0, S, chunk):
            zc = z[s0: s0 + chunk]
            Sc = zc.shape[0]
            Phi = local_feats(zc, m)                                      # (Sc, N, m)
            C = torch.einsum("snm,mrc->snrc", Phi, A[0])
            I = eye.expand(Sc, 1, chi, chi)
            suf = _scan_suf(C)
            prem = torch.cat([I, _scan_pre(C)[:, :-1]], 1)                # Pre_{i-1}
            sufp = torch.cat([suf[:, 1:], I], 1)                          # Suf_{i+1}
            E = suf @ prem
            ys.append((Bm.transpose(-1, -2) * E).sum((-1, -2)))
            Mpre, Msuf = Bm @ suf, prem @ Bm                              # B Suf_i, Pre_{i-1} B
            JA = torch.zeros(Sc, N, nA, dtype=dt, device=dev)
            D = torch.zeros(Sc, nA, chi, chi, dtype=dt, device=dev)       # dPre[u, v] / dA^(a)[r, c], rows (a, r, c)
            for k in range(N - 1):                                        # D = dPre_k: the share of output k + 1
                D = D @ C[:, k, None]
                torch.diagonal(D.view(Sc, m, chi, chi, chi, chi), 0, 3, 5).add_(
                    torch.einsum("sa,sur->saru", Phi[:, k], prem[:, k])[..., None])
                JA[:, k + 1] += torch.einsum("sduv,svu->sd", D, Mpre[:, k + 1])
            D = torch.zeros(Sc, nA, chi, chi, dtype=dt, device=dev)       # dSuf[u, v] / dA^(a)[r, c]
            for k in range(N - 1, -1, -1):                                # D = dSuf_k: the share of output k
                D = C[:, k, None] @ D
                torch.diagonal(D.view(Sc, m, chi, chi, chi, chi), 0, 2, 4).add_(
                    torch.einsum("sa,scv->sacv", Phi[:, k], sufp[:, k])[..., None])
                JA[:, k] += torch.einsum("sduv,svu->sd", D, Msuf[:, k])
            Js.append(torch.cat([JA.reshape(Sc * N, nA), E.transpose(-1, -2).reshape(Sc * N, chi * chi)], 1))
            del C, suf, prem, sufp, E, Mpre, Msuf, JA, D
        return torch.cat(ys), torch.cat(Js)

    def jacobian_pairs(self, th, z, mem=1.5e9):
        """y (S, N) and the Jacobian (S N, P), rows s N + i.  For output i (chain C_i ... C_{i-1})
        and the site at position k of that chain: dy_i/dA^(a)[r, c] = phi_a(z) (R_k B_i L_k)[c, r]
        with L_k, R_k the products before and after it; dy_i/dB_i[c, r] = E_i[r, c]."""
        A, B = self.unpack(th)
        S, N = z.shape
        chi, m = self.chi, self.m
        Af, Bf = A.expand(N, -1, -1, -1), B.expand(N, -1, -1)
        eye = torch.eye(chi, dtype=th.dtype, device=th.device)
        ar = torch.arange(N, device=th.device)
        chunk = max(1, int(mem // (8 * N * N * chi * chi)))
        ys, Js = [], []
        for s0 in range(0, S, chunk):
            zc = z[s0: s0 + chunk]
            Sc = zc.shape[0]
            Phi = local_feats(zc, m)
            C = torch.einsum("snm,nmrc->snrc", Phi, Af)
            Q = eye.expand(Sc, N, chi, chi)
            Qs = [None] * N
            Qs[N - 1] = Q
            for k in range(N - 1, 0, -1):                       # Q_k: the sites after position k
                Q = torch.roll(C, -k, 1) @ Q
                Qs[k - 1] = Q
            JA = torch.zeros((Sc, N, m, chi, chi) if self.shared else (Sc, N, N, m, chi, chi),
                             dtype=th.dtype, device=th.device)
            P = eye.expand(Sc, N, chi, chi)                      # P_k: the sites before position k
            for k in range(N):
                Ck = torch.roll(C, -k, 1)                       # Ck[:, i] = C[:, (i + k) mod N]
                G = Qs[k] @ Bf @ P
                Qs[k] = None
                part = torch.roll(Phi, -k, 1)[..., None, None] * G.transpose(-1, -2)[:, :, None]
                if self.shared:
                    JA += part
                else:
                    JA[:, ar, (ar + k) % N] = part
                P = P @ Ck
            ys.append((Bf.transpose(-1, -2) * P).sum((-1, -2)))
            Et = P.transpose(-1, -2)
            if self.shared:
                JB = Et.reshape(Sc * N, chi * chi)
            else:
                JB = torch.zeros(Sc, N, N, chi, chi, dtype=th.dtype, device=th.device)
                JB[:, ar, ar] = Et
                JB = JB.reshape(Sc * N, -1)
            Js.append(torch.cat([JA.reshape(Sc * N, -1), JB], 1))
            del JA, JB, Qs, Q, P, C
        return torch.cat(ys), torch.cat(Js)


# ============================= Levenberg-Marquardt =============================
def lm(ring, th0, z, y, n_iter, geodesic=True, ckpt_every=CKPT_EVERY, deadline=None, log=None, dual=False, **kw):
    """Levenberg-Marquardt on all parameters, residual r = (y_hat - y) / RMS(y): M = J^T J + lambda
    diag(J^T J) (+ 1e-12 x its largest entry), step delta = -M^-1 J^T r; with geodesic acceleration
    also a = -M^-1 J^T r_vv, r_vv = 2/h [(r(p + h delta) - r(p))/h - J delta], and the candidate
    delta + a/2 if |a| < 0.75 |delta|.  The better candidate is accepted if it lowers the loss
    (lambda / 3), otherwise lambda x 4 and again with the same J (stop above 1e10).  History rows:
    iteration, relative error sqrt(mean r^2), lambda, accelerated step taken, tries, seconds.
    dual: the same steps through the residual-sized system, for P much larger than the number of
    residuals (the P x P matrix J^T J would not fit): with M = J^T J + E, E diagonal, and K = J E^-1/2,
    M^-1 J^T v = E^-1/2 K^T (K K^T + I)^-1 v."""
    s = dict(LM_SET, **kw)
    scale = float(y.pow(2).mean().sqrt())
    yv = y.reshape(-1)
    nres = yv.numel()

    def res(th):
        return (ring.forward(th, z).reshape(-1) - yv) / scale

    t0 = time.time()
    th = th0.clone()
    r = res(th)
    loss = 0.5 * float(r @ r)
    lam = s["lam0"]
    rel = lambda L: float(np.sqrt(2.0 * L / nres))
    hist = [(0, rel(loss), lam, 0, 0, 0.0)]
    snaps = {0: th.clone()}
    why, it = "iterations", 0
    for it in range(1, n_iter + 1):
        if deadline is not None and time.time() > deadline:
            why, it = "time", it - 1
            break
        yJ, J = ring.jacobian(th, z)
        J /= scale
        r = (yJ.reshape(-1) - yv) / scale
        if dual:
            JtJ = None
            dg = J.pow(2).sum(0)
        else:
            JtJ = J.T @ J
            g = J.T @ r
            dg = JtJ.diagonal().clone()
        jit = 1e-12 * float(dg.max())
        tries, took_acc, accepted = 0, 0, False
        while lam <= s["lam_max"]:
            tries += 1
            if dual:
                ei = (lam * dg + jit).rsqrt()                     # E^-1/2
                K = J * ei
                L, info = torch.linalg.cholesky_ex(K @ K.T + torch.eye(nres, dtype=J.dtype, device=J.device))
                solve = lambda v: -ei * (K.T @ torch.cholesky_solve(v[:, None], L)[:, 0])   # -M^-1 J^T v
            else:
                L, info = torch.linalg.cholesky_ex(JtJ + torch.diag(lam * dg + jit))
            if int(info) != 0:
                lam *= s["up"]
                continue
            delta = solve(r) if dual else -torch.cholesky_solve(g[:, None], L)[:, 0]
            cands = [(delta, 0)]
            if geodesic:
                h = s["h"]
                rvv = (2.0 / h) * ((res(th + h * delta) - r) / h - J @ delta)
                acc = solve(rvv) if dual else -torch.cholesky_solve((J.T @ rvv)[:, None], L)[:, 0]
                if float(acc.norm()) < s["accel"] * float(delta.norm()):
                    cands.append((delta + 0.5 * acc, 1))
            best = None
            for step, tag in cands:
                rc = res(th + step)
                lc = 0.5 * float(rc @ rc)
                if np.isfinite(lc) and (best is None or lc < best[0]):
                    best = (lc, step, tag)
            if best is not None and best[0] < loss:
                th, loss, took_acc, accepted = th + best[1], best[0], best[2], True
                lam = max(lam / s["down"], s["lam_min"])
                break
            lam *= s["up"]
        hist.append((it, rel(loss), lam, took_acc, tries, time.time() - t0))
        if log and (it % log == 0 or it == 1):
            print(f"    it {it:5d}: rel {rel(loss):.3e}  lambda {lam:.1e}  acc {took_acc}  tries {tries}  "
                  f"{time.time() - t0:.0f} s", flush=True)
        if it % ckpt_every == 0:
            snaps[it] = th.clone()
        if not accepted:
            why = "lambda"
            break
    snaps[it] = th.clone()
    return dict(theta=th, snaps=snaps, hist=np.array(hist), why=why, iters=it, rel=rel(loss),
                sec=time.time() - t0)


# ============================= the rings with delays ===========================
def _phi(z):
    return torch.stack([torch.ones_like(z), z], -1)                    # (..., N, L, 2)


class DRing:
    """Shared-core ring over the sites (v, j), variable-major, local map (1, z): cores A (L, 2, chi, chi), one
    per delay slot j, readout B (chi, chi); block P_v = C_0 ... C_{L-1}, C_j = A[j, 0] + z_{v, j} A[j, 1];
    y_i = Tr(B P_i ... P_{N-1} P_0 ... P_{i-1}).  Inputs z (..., N, L)."""

    def __init__(self, N, chi, L, dev=None):
        self.N, self.chi, self.L, self.dev = N, chi, L, dev
        self.nA = L * 2 * chi * chi
        self.P = self.nA + chi * chi
        self.shared, self.m = True, 2

    def unpack(self, th):
        return th[: self.nA].view(self.L, 2, self.chi, self.chi), th[self.nA:].view(self.chi, self.chi)

    def unpack_k(self, ths):
        K = ths.shape[0]
        return (ths[:, : self.nA].view(K, self.L, 2, self.chi, self.chi),
                ths[:, self.nA:].view(K, 1, self.chi, self.chi))

    def pack(self, A, B):
        return torch.cat([A.reshape(-1), B.reshape(-1)])

    def slots(self, A, z):
        """[C_j] (..., N, chi, chi); A (L, 2, chi, chi) or batched (K, L, 2, chi, chi) with z (K, N, L)."""
        if A.dim() == 4:
            return [A[j, 0] + z[..., j, None, None] * A[j, 1] for j in range(self.L)]
        return [A[:, None, j, 0] + z[..., j, None, None] * A[:, None, j, 1] for j in range(self.L)]

    def blocks(self, A, z):
        Cs = self.slots(A, z)
        P = Cs[0]
        for Cj in Cs[1:]:
            P = P @ Cj
        return P

    def envs(self, A, z):
        P = self.blocks(A, z)
        chi = self.chi
        eye = torch.eye(chi, dtype=P.dtype, device=P.device).expand(*P.shape[:-3], 1, chi, chi)
        return _scan_suf(P) @ torch.cat([eye, _scan_pre(P)[..., :-1, :, :]], -3)

    def out(self, A, B, z):
        return (B.transpose(-1, -2) * self.envs(A, z)).sum((-1, -2))

    def forward(self, th, z):
        A, B = self.unpack(th)
        return self.out(A, B, z)

    def field(self, th, mu, sd):
        A, B = self.unpack(th)
        return lambda x, past, rows=None: self.out(A, B, (_zin(x, past) - mu) / sd)

    def field_k(self, ths, mu, sd):
        A, B = self.unpack_k(ths)
        return lambda x, past, rows: self.out(A[rows], B[rows], (_zin(x, past) - mu) / sd)

    def local_start(self, gen):
        chi, L = self.chi, self.L
        A = torch.zeros(L, 2, chi, chi, dtype=torch.float64)
        A[:, 0] = torch.eye(chi, dtype=torch.float64)
        A[0, 0, 0, 0], A[0, 1, 0, 1] = 0.0, 1.0
        if chi >= 4:
            A[0, 0, 3, 3], A[0, 1, 2, 3] = 0.0, 1.0
        A += NOISE * min(1.0, NOISE_N / (self.N * L)) * torch.randn(A.shape, generator=gen, dtype=torch.float64)
        return A.to(self.dev)

    def readout(self, A, z, y):
        X = self.envs(A, z).transpose(-1, -2).reshape(-1, self.chi * self.chi)
        return (torch.linalg.pinv(X) @ y.reshape(-1)).view(self.chi, self.chi)

    def jacobian(self, th, z, mem=None):
        """y (S, N) and the Jacobian (S N, P), rows s N + i, by one sweep each way along the ring (as
        Ring.jacobian_sweep, with blocks): dPre_k = dPre_{k-1} P_k + Pre_{k-1} dP_k, dSuf_k = P_k dSuf_{k+1}
        + dP_k Suf_{k+1}, dP_k / dA[j, a][r, c] = phi_a(z_kj) L_kj e_r e_c^T R_kj (L_kj, R_kj the slots
        before and after j in block k); dy_i = Tr(B Suf_i dPre_{i-1}) + Tr(Pre_{i-1} B dSuf_i)."""
        A, Bm = self.unpack(th)
        S, N, L = z.shape
        chi, nA = self.chi, self.nA
        dt, dev = th.dtype, th.device
        eye = torch.eye(chi, dtype=dt, device=dev)
        if mem is None:                                       # bytes for one chunk; L96_JAC_MEM_N<N>: this N only
            mem = float(os.environ.get(f"L96_JAC_MEM_N{N}", os.environ.get("L96_JAC_MEM", 4e9)))
        chunk = max(1, int(mem // (8 * (N * (nA + chi * chi) * 4 + 6 * nA * chi * chi))))   # JA, and D, Dt
        ys, Js = [], []
        for s0 in range(0, S, chunk):
            zc = z[s0: s0 + chunk]
            Sc = zc.shape[0]
            Phi = _phi(zc)                                                # (Sc, N, L, 2)
            Cs = self.slots(A, zc)
            I = eye.expand(Sc, N, chi, chi)
            Lm = [I]
            for Cj in Cs[:-1]:
                Lm.append(Lm[-1] @ Cj)
            Rm = [I]
            for Cj in Cs[:0:-1]:
                Rm.append(Cj @ Rm[-1])
            Lm, Rm = torch.stack(Lm, 2), torch.stack(Rm[::-1], 2)        # (Sc, N, L, chi, chi)
            P = Lm[:, :, -1] @ Cs[-1]
            I1 = eye.expand(Sc, 1, chi, chi)
            suf = _scan_suf(P)
            prem = torch.cat([I1, _scan_pre(P)[:, :-1]], 1)            # Pre_{i-1}
            sufp = torch.cat([suf[:, 1:], I1], 1)                         # Suf_{i+1}
            E = suf @ prem
            ys.append((Bm.T * E).sum((-1, -2)))
            Mpre = (Bm @ suf).transpose(-1, -2).reshape(Sc, N, chi * chi, 1)   # (B Suf_i)^T
            Msuf = (prem @ Bm).reshape(Sc, N, chi * chi, 1)                    # (Pre_{i-1} B), read as [v, u]
            JA = torch.zeros(Sc, N, nA, dtype=dt, device=dev)
            D = torch.zeros(Sc, nA * chi, chi, dtype=dt, device=dev)      # dPre[(j a r c) u, v]
            for k in range(N - 1):
                D = D @ P[:, k]
                X = prem[:, k, None] @ Lm[:, k]                           # (Sc, L, chi, chi): Pre_{k-1} L_kj
                D += torch.einsum("sja,sjur,sjcv->sjarcuv", Phi[:, k], X, Rm[:, k]).reshape(Sc, nA * chi, chi)
                JA[:, k + 1] += (D.view(Sc, nA, chi * chi) @ Mpre[:, k + 1])[..., 0]
            Dt = torch.zeros(Sc, nA * chi, chi, dtype=dt, device=dev)     # dSuf^T[(j a r c) v, u]
            for k in range(N - 1, -1, -1):
                Dt = Dt @ P[:, k].transpose(-1, -2)
                RS = Rm[:, k] @ sufp[:, k, None]                          # R_kj Suf_{k+1}
                Dt += torch.einsum("sja,sjcv,sjur->sjarcvu", Phi[:, k], RS, Lm[:, k]).reshape(Sc, nA * chi, chi)
                JA[:, k] += (Dt.view(Sc, nA, chi * chi) @ Msuf[:, k])[..., 0]
            Js.append(torch.cat([JA.reshape(Sc * N, nA), E.transpose(-1, -2).reshape(Sc * N, chi * chi)], 1))
            del Cs, Lm, Rm, P, suf, prem, sufp, E, Mpre, Msuf, JA, D, Dt
        return torch.cat(ys), torch.cat(Js)


class NURing(DRing):
    """Non-uniform delay ring: the sites, blocks and outputs of DRing, but every site (v, j) has its own core
    A[v, j] (2, chi, chi) and every output i its own readout B_i: C_{v,j} = A[v, j, 0] + z_{v,j} A[v, j, 1],
    P_v = C_{v,0} ... C_{v,L-1}, y_i = Tr(B_i P_i ... P_{i-1}); N L 2 chi^2 + N chi^2 parameters (3584 at N = 8,
    7168 at N = 16; k = 2, chi = 8).  Start: DRing's start at every site, each site with its own noise."""

    def __init__(self, N, chi, L, dev=None):
        super().__init__(N, chi, L, dev)
        self.nA = N * L * 2 * chi * chi
        self.P = self.nA + N * chi * chi
        self.shared = False

    def unpack(self, th):
        N, L, chi = self.N, self.L, self.chi
        return th[: self.nA].view(N, L, 2, chi, chi), th[self.nA:].view(N, chi, chi)

    def unpack_k(self, ths):
        K, N, L, chi = ths.shape[0], self.N, self.L, self.chi
        return ths[:, : self.nA].view(K, N, L, 2, chi, chi), ths[:, self.nA:].view(K, N, chi, chi)

    def slots(self, A, z):
        """[C_j] (..., N, chi, chi); A (N, L, 2, chi, chi) or batched (K, N, L, 2, chi, chi) with z (K, N, L)."""
        if A.dim() == 5:
            return [A[:, j, 0] + z[..., j, None, None] * A[:, j, 1] for j in range(self.L)]
        return [A[:, :, j, 0] + z[..., j, None, None] * A[:, :, j, 1] for j in range(self.L)]

    def local_start(self, gen):
        chi, L, N = self.chi, self.L, self.N
        A = torch.zeros(N, L, 2, chi, chi, dtype=torch.float64)
        A[:, :, 0] = torch.eye(chi, dtype=torch.float64)
        A[:, 0, 0, 0, 0], A[:, 0, 1, 0, 1] = 0.0, 1.0
        if chi >= 4:
            A[:, 0, 0, 3, 3], A[:, 0, 1, 2, 3] = 0.0, 1.0
        A += NOISE * min(1.0, NOISE_N / (N * L)) * torch.randn(A.shape, generator=gen, dtype=torch.float64)
        return A.to(self.dev)

    def readout(self, A, z, y):
        """Least-squares readout of every output (minimum norm if underdetermined)."""
        X = self.envs(A, z).transpose(-1, -2).reshape(z.shape[0], self.N, -1)     # dy_i/dB_i[r, c] = E_i[c, r]
        b = torch.linalg.pinv(X.transpose(0, 1)) @ y.T[:, :, None]                  # (N, chi^2, 1)
        return b.view(self.N, self.chi, self.chi)

    def jacobian(self, th, z, mem=1.5e9):
        """y (S, N) and the Jacobian (S N, P), rows s N + i, in pairs (output i, block k = i + d): with X = P_i ...
        P_{k-1}, Y = P_{k+1} ... P_{i-1} and L_kj, R_kj the slots before and after j in block k,
        dy_i / dA[k, j, a][r, c] = phi_a(z_kj) (R_kj Y B_i X L_kj)[c, r]; dy_i / dB_i[r, c] = E_i[c, r]."""
        A, Bm = self.unpack(th)
        S, N, L = z.shape
        chi = self.chi
        dt, dev = th.dtype, th.device
        eye = torch.eye(chi, dtype=dt, device=dev)
        ar = torch.arange(N, device=dev)
        chunk = max(1, int(mem // (8 * N * N * chi * chi * (2 * L + 1) * 2)))
        ys, Js = [], []
        for s0 in range(0, S, chunk):
            zc = z[s0: s0 + chunk]
            Sc = zc.shape[0]
            Phi = _phi(zc)                                                # (Sc, N, L, 2)
            Cs = self.slots(A, zc)
            I = eye.expand(Sc, N, chi, chi)
            Lm = [I]
            for Cj in Cs[:-1]:
                Lm.append(Lm[-1] @ Cj)
            Rm = [I]
            for Cj in Cs[:0:-1]:
                Rm.append(Cj @ Rm[-1])
            Lm, Rm = torch.stack(Lm, 2), torch.stack(Rm[::-1], 2)        # (Sc, N, L, chi, chi)
            P = Lm[:, :, -1] @ Cs[-1]
            Ys = [None] * N                                               # Ys[d][:, i] = P_{i+d+1} ... P_{i+N-1}
            Q = I
            Ys[N - 1] = Q
            for d in range(N - 1, 0, -1):
                Q = torch.roll(P, -d, 1) @ Q
                Ys[d - 1] = Q
            JA = torch.zeros(Sc, N, N, L, 2, chi, chi, dtype=dt, device=dev)
            X = I                                                         # X[:, i] = P_i ... P_{i+d-1}
            for d in range(N):
                G = Ys[d] @ Bm @ X                                        # the ring around block k = i + d, B_i inserted
                Ys[d] = None
                H = torch.roll(Rm, -d, 1) @ G[:, :, None] @ torch.roll(Lm, -d, 1)
                JA[:, ar, (ar + d) % N] = torch.roll(Phi, -d, 1)[..., None, None] * H.transpose(-1, -2)[:, :, :, None]
                X = X @ torch.roll(P, -d, 1)
            ys.append((Bm.transpose(-1, -2) * X).sum((-1, -2)))          # X = E_i now
            JB = torch.zeros(Sc, N, N, chi, chi, dtype=dt, device=dev)
            JB[:, ar, ar] = X.transpose(-1, -2)
            Js.append(torch.cat([JA.reshape(Sc * N, -1), JB.reshape(Sc * N, -1)], 1))
            del Cs, Lm, Rm, P, Ys, Q, JA, JB, X, G, H
        return torch.cat(ys), torch.cat(Js)


def _zin(x, past):
    """(B, N, L) from x (B, N) and past (B, k, N)."""
    if past is None:
        return x[..., None]
    return torch.cat([x[:, None], past], 1).transpose(1, 2)
