"""Periodic TV/TGV deblurring. No clipping or recentering in optimization."""

import time
import numpy as np
from scipy.fftpack import fft2, ifft2


def Dx(u):
    return np.roll(u, -1, axis=1) - u


def Dy(u):
    return np.roll(u, -1, axis=0) - u


def DxT(p):
    return np.roll(p, 1, axis=1) - p


def DyT(p):
    return np.roll(p, 1, axis=0) - p


def gaussian_kernel(size, sigma):
    ax = np.arange(size) - size // 2
    x, y = np.meshgrid(ax, ax)
    k = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return k / k.sum()


def blur_transfer(shape, size=15, sigma=15):
    """EXACT reference placement: upper-left PSF, without fftshift."""
    if min(shape) < size:
        raise ValueError("Image smaller than PSF")
    gaussian = np.zeros(shape)
    gaussian[0:size, 0:size] = gaussian_kernel(size, sigma)
    return fft2(gaussian)


def apply_A(u, H):
    return np.real(ifft2(H * fft2(u)))


def apply_AT(y, H):
    return np.real(ifft2(np.conj(H) * fft2(y)))


def fft_inverse_noiseless(b, H):
    """Diagnostic inverse for exact noiseless data and a nonsingular transfer.

    This control is not TV/TGV and does not regularize noisy observations.
    It isolates regularization bias from a sign or blur-operator mistake.
    """
    if b.shape != H.shape or b.ndim != 2:
        raise ValueError("b and H must be matching 2D arrays")
    if not np.isfinite(H).all() or np.any(np.abs(H) == 0):
        raise ValueError("Noiseless inversion requires finite nonzero transfer values")
    return np.real(ifft2(fft2(b) / H))


def snr_db(gt, est):
    error = np.sum((gt - est) ** 2)
    return float(10 * np.log10(np.sum(gt**2) / error)) if error else float("inf")


def mse(gt, est):
    return float(np.mean((gt - est) ** 2))


def E(w):
    """Store symmetric matrix as (xx, yy, xy), with xy duplicated."""
    return np.array([Dx(w[0]), Dy(w[1]), 0.5 * (Dy(w[0]) + Dx(w[1]))])


def ET(q):
    """Adjoint under Frobenius inner product: xx*xx + yy*yy + 2*xy*xy."""
    return np.array([DxT(q[0]) + DyT(q[2]), DyT(q[1]) + DxT(q[2])])


def frob(q):
    return np.sqrt(q[0] ** 2 + q[1] ** 2 + 2 * q[2] ** 2)


def prox_data(v, b, H, tau):
    return np.real(
        ifft2((fft2(v) + tau * np.conj(H) * fft2(b)) / (1 + tau * np.abs(H) ** 2))
    )


def objective(u, b, H, lam, w=None, alpha1=1, alpha0=2):
    data = 0.5 * np.sum((apply_A(u, H) - b) ** 2)
    if w is None:
        return float(data + lam * np.sum(np.hypot(Dx(u), Dy(u))))
    return float(
        data
        + lam * alpha1 * np.sum(np.hypot(Dx(u) - w[0], Dy(u) - w[1]))
        + lam * alpha0 * np.sum(frob(E(w)))
    )


def _solve(b, H, lam, alpha1, alpha0, n_iter, tol, gt, mode, snapshot_every):
    if any(not np.isfinite(a) or a <= 0 for a in (lam, alpha1, alpha0)):
        raise ValueError("Weights must be finite and positive")
    if any(
        not isinstance(k, (int, np.integer)) or k < 1 for k in (n_iter, snapshot_every)
    ):
        raise ValueError("n_iter and snapshot_every must be positive integers")
    b = np.asarray(b, dtype=float)
    if b.ndim != 2 or H.shape != b.shape:
        raise ValueError("b and H must be matching 2D arrays")
    # ||E||^2 <= 8; ||K_TGV||^2 <= lambda_max([[8,sqrt(8)],[sqrt(8),9]])
    L2 = (
        (17 + np.sqrt(33)) / 2
        if mode == "tgv"
        else (np.max(np.abs(H)) ** 2 + 8 if mode == "tv" else 8)
    )
    # relevant code starts here
    sigma = tau = 0.99 / np.sqrt(L2)
    u = b.copy()
    ubar = u.copy()
    p = np.zeros((2, *b.shape))
    y = np.zeros_like(b)
    w = np.zeros_like(p)
    wbar = w.copy()
    q = np.zeros((3, *b.shape))
    # Precompute the constant part of the EXACT Fourier proximal update.
    data_fft = tau * np.conj(H) * fft2(b)
    denominator = 1 + tau * np.abs(H) ** 2
    history = []
    snapshots = {0: u.copy()}
    start = time.perf_counter()
    history.append(
        [
            0,
            mse(gt, u) if gt is not None else np.nan,
            snr_db(gt, u) if gt is not None else np.nan,
            objective(u, b, H, lam, w if mode == "tgv" else None, alpha1, alpha0),
            np.nan,
            np.nan,
        ]
    )
    c1 = lam * (alpha1 if mode == "tgv" else 1)
    c0 = lam * alpha0
    for k in range(1, n_iter + 1):
        if mode == "tv":
            y = (y + sigma * (apply_A(ubar, H) - b)) / (1 + sigma)
        p += sigma * (
            np.array([Dx(ubar), Dy(ubar)]) - (wbar if mode == "tgv" else 0)
        )  # ~p = p_k -  σ(∇u - w)
        p /= np.maximum(1, np.hypot(p[0], p[1]) / c1)  # p_{k+1} = ~p/max(1, ||~p||/c1)
        if mode == "tgv":
            q += sigma * E(wbar)
            q /= np.maximum(1, frob(q) / c0)
            w_new = w + tau * (p - ET(q))
        div = DxT(p[0]) + DyT(p[1])
        u_new = (
            u - tau * (apply_AT(y, H) + div)
            if mode == "tv"
            else np.real(ifft2((fft2(u - tau * div) + data_fft) / denominator))
        )
        r = np.sqrt(np.sum((u_new - u) ** 2)) / max(1, np.sqrt(np.sum(u * u)))
        joint = (
            r
            if mode != "tgv"
            else np.sqrt(np.sum((u_new - u) ** 2) + np.sum((w_new - w) ** 2))
            / max(1, np.sqrt(np.sum(u * u) + np.sum(w * w)))
        )
        ubar = 2 * u_new - u
        u = u_new
        if mode == "tgv":
            wbar = 2 * w_new - w
            w = w_new
        history.append(
            [
                k,
                mse(gt, u) if gt is not None else np.nan,
                snr_db(gt, u) if gt is not None else np.nan,
                objective(u, b, H, lam, w if mode == "tgv" else None, alpha1, alpha0),
                r,
                joint,
            ]
        )
        if k % snapshot_every == 0:
            snapshots[k] = u.copy()
        if tol > 0 and joint < tol:
            break
    snapshots[k] = u.copy()
    return dict(
        u=u,
        w=w if mode == "tgv" else None,
        history=np.asarray(history),
        snapshots=snapshots,
        iterations=k,
        stopped_by_tolerance=bool(tol > 0 and joint < tol),
        seconds=time.perf_counter() - start,
        tau=float(tau),
        sigma=float(sigma),
        theta=1,
        L2=float(L2),
    )


def pdhg_tv_deblur(b, H, lam, n_iter=500, tol=1e-6, gt=None, snapshot_every=100):
    """Reference TV algorithm, unchanged updates; history and H made explicit."""
    return _solve(b, H, lam, 1, 2, n_iter, tol, gt, "tv", snapshot_every)


def pdhg_tv_prox_deblur(b, H, lam, n_iter=500, tol=1e-6, gt=None, snapshot_every=100):
    """The paper's TV splitting (FFT proximal fidelity), for verification."""
    return _solve(b, H, lam, 1, 2, n_iter, tol, gt, "tv_prox", snapshot_every)


def pdhg_tgv_deblur(
    b, H, lam, alpha1=1, alpha0=2, n_iter=500, tol=1e-6, gt=None, snapshot_every=100
):
    """TGV updates with effective weights lam*alpha1 and lam*alpha0.

    See pdhg_tgv_deblur_weights for the direct alpha weights in the derivation.
    theta=1; tau=sigma=.99/sqrt((17+sqrt(33))/2).
    """
    return _solve(b, H, lam, alpha1, alpha0, n_iter, tol, gt, "tgv", snapshot_every)


def pdhg_tgv_deblur_weights(
    b, H, alpha1, alpha0, n_iter=500, tol=1e-6, gt=None, snapshot_every=100
):
    """Direct implementation of the derivation with radii alpha1 and alpha0.

    Minimize .5*||Au-b||^2 + alpha1*||grad(u)-w||_2,1 + alpha0*||Ew||_F,1.
    b is the observed image denoted f in the derivation. The factored API
    is equivalent when alpha1_here=lam*alpha1_code and alpha0_here=lam*alpha0_code.
    theta=1; tau=sigma=.99/sqrt((17+sqrt(33))/2).
    """
    return _solve(b, H, 1.0, alpha1, alpha0, n_iter, tol, gt, "tgv", snapshot_every)


def random_search(
    method,
    b,
    H,
    gt,
    trials=16,
    n_iter=2000,
    seed=473,
    lam_bounds=(1e-5, 1e-1),
    ratio_bounds=(0.5, 8),
):
    """Seeded log-uniform random search, ranked by terminal oracle MSE.

    alpha1 is fixed to 1 to eliminate redundant parameter scaling.
    This is simulation tuning using clean truth, not cross-validation.
    """
    if method not in ("tv", "tgv"):
        raise ValueError("method must be tv or tgv")
    rng = np.random.default_rng(seed)
    runs = []
    for i in range(trials):
        lam = float(10 ** rng.uniform(*np.log10(lam_bounds)))
        params = dict(lam=lam)
        if method == "tgv":
            params.update(
                alpha1=1.0, alpha0=float(10 ** rng.uniform(*np.log10(ratio_bounds)))
            )
        fn = pdhg_tv_deblur if method == "tv" else pdhg_tgv_deblur
        result = fn(b, H, **params, n_iter=n_iter, tol=0, gt=gt)
        runs.append(dict(params=params, result=result, trial=i))
    return runs
