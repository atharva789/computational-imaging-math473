#!/usr/bin/env python3
"""Reproducible Math 473 periodic Tikhonov deconvolution experiment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


DEFAULT_LAMBDAS = (1e-6, 1e-4, 1e-2, 1.0, 1e2)


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Return the normalized kernel used in the supplied assignment code."""
    if size < 1 or size % 2 == 0:
        raise ValueError("kernel size must be a positive odd integer")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    x = np.linspace(-size // 2, size // 2, size)
    y = np.linspace(-size // 2, size // 2, size)
    x, y = np.meshgrid(x, y)
    kernel = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
    return kernel / np.sum(kernel)


def padded_psf(shape: tuple[int, int], size: int, sigma: float) -> np.ndarray:
    """Put the small PSF in the upper-left corner of a full image array."""
    psf = gaussian_kernel(size, sigma)
    full = np.zeros(shape, dtype=float)
    full[:size, :size] = psf
    return full


def circular_blur(image: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Apply circular convolution using the FFT convention of the prompt."""
    return np.real(np.fft.ifft2(np.fft.fft2(image) * np.fft.fft2(psf)))


def backward_difference_symbol(shape: tuple[int, int]) -> np.ndarray:
    """Return |d1|^2 + |d2|^2 for periodic backward differences."""
    nr, nc = shape
    row = np.arange(nr, dtype=float)[:, None]
    col = np.arange(nc, dtype=float)[None, :]
    row_term = 4.0 * np.sin(np.pi * row / nr) ** 2
    col_term = 4.0 * np.sin(np.pi * col / nc) ** 2
    return row_term + col_term


def tikhonov_deconvolution(
    data: np.ndarray, psf: np.ndarray, lam: float
) -> np.ndarray:
    """Solve the stated objective by Fourier diagonalization.

    The objective has 1/2 on the data term but not on the penalty, hence the
    normal-equation denominator contains 2*lambda.
    """
    if lam <= 0:
        raise ValueError("lambda must be positive")
    a_hat = np.fft.fft2(psf)
    b_hat = np.fft.fft2(data)
    reg_symbol = backward_difference_symbol(data.shape)
    denominator = np.abs(a_hat) ** 2 + 2.0 * lam * reg_symbol
    u_hat = np.conj(a_hat) * b_hat / denominator
    return np.real(np.fft.ifft2(u_hat))


def mse(reference: np.ndarray, estimate: np.ndarray) -> float:
    return float(np.mean((reference - estimate) ** 2))


def snr(reference: np.ndarray, estimate: np.ndarray) -> float:
    error_energy = np.sum((reference - estimate) ** 2)
    return float(10.0 * np.log10(np.sum(reference**2) / error_energy))


def parse_lambdas(value: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("lambdas must be positive comma-separated values")
    return values


def save_input_figure(gt: np.ndarray, blurred: np.ndarray, noisy: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2), constrained_layout=True)
    for axis, image, title in zip(
        axes,
        (gt, blurred, noisy),
        ("Ground truth", "Blurred", "Blurred + noise"),
    ):
        axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(title)
        axis.axis("off")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_reconstruction_figure(
    gt: np.ndarray, estimate: np.ndarray, lam: float, path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2), constrained_layout=True)
    for axis, image, title in zip(axes, (gt, estimate), ("Ground truth", "Best reconstruction")):
        axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(rf"Periodic Tikhonov deconvolution ($\lambda={lam:.0e}$)")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    data = loadmat(args.data)
    if args.variable not in data:
        raise KeyError(f"variable {args.variable!r} not found in {args.data}")
    ground_truth = np.asarray(data[args.variable], dtype=float)
    if ground_truth.ndim != 2:
        raise ValueError("ground truth must be a 2D array")

    rng = np.random.default_rng(args.seed)
    psf = padded_psf(ground_truth.shape, args.kernel_size, args.sigma)
    blurred = circular_blur(ground_truth, psf)
    noisy = blurred + rng.normal(0.0, args.noise_std, ground_truth.shape)

    args.output.mkdir(parents=True, exist_ok=True)
    image_dir = args.output / "figures"
    image_dir.mkdir(parents=True, exist_ok=True)
    save_input_figure(ground_truth, blurred, noisy, image_dir / "input_triptych.png")

    results: list[dict[str, float]] = []
    reconstructions: list[np.ndarray] = []
    for lam in args.lambdas:
        reconstruction = tikhonov_deconvolution(noisy, psf, lam)
        reconstructions.append(reconstruction)
        results.append({"lambda": lam, "snr": snr(ground_truth, reconstruction), "mse": mse(ground_truth, reconstruction)})

    best_index = int(np.argmax([row["snr"] for row in results]))
    best = results[best_index]
    save_reconstruction_figure(
        ground_truth,
        reconstructions[best_index],
        best["lambda"],
        image_dir / "reconstruction_best.png",
    )

    with (args.output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("lambda", "snr_db", "mse"))
        writer.writeheader()
        for row in results:
            writer.writerow({"lambda": row["lambda"], "snr_db": row["snr"], "mse": row["mse"]})
    (args.output / "experiment_summary.txt").write_text(
        f"seed={args.seed}\nnoise_std={args.noise_std}\n"
        f"kernel_size={args.kernel_size}\nsigma={args.sigma}\n"
        f"best_lambda={best['lambda']:.12g}\nbest_snr_db={best['snr']:.12g}\n"
        f"best_mse={best['mse']:.12g}\n",
        encoding="utf-8",
    )

    print("lambda\tSNR (dB)\tMSE")
    for row in results:
        print(f"{row['lambda']:.0e}\t{row['snr']:.6f}\t{row['mse']:.8f}")
    print(f"best lambda by SNR: {best['lambda']:.0e}")


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "CleanPhantom256.mat")
    parser.add_argument("--variable", default="CleanPhantom256")
    parser.add_argument("--output", type=Path, default=root)
    parser.add_argument("--seed", type=int, default=473)
    parser.add_argument("--noise-std", type=float, default=0.03)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--sigma", type=float, default=3.0)
    parser.add_argument(
        "--lambdas",
        type=parse_lambdas,
        default=DEFAULT_LAMBDAS,
        help="comma-separated positive values, e.g. 1e-6,1e-4,1e-2,1,1e2",
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
