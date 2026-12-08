from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)


def save_problem_8() -> None:
    # Load the image from a relative path next to this script.
    input_path = Path(__file__).resolve().parent / "image_A_grayscale.png"
    A = np.asarray(Image.open(input_path).convert("L"), dtype=float) / 255.0
    B = np.roll(np.roll(A, 30, axis=0), 30, axis=1)

    # Fourier magnitudes, centered at the zero-frequency component.
    FA = np.fft.fftshift(np.fft.fft2(A))
    FB = np.fft.fftshift(np.fft.fft2(B))
    magA = np.log1p(np.abs(FA))
    magB = np.log1p(np.abs(FB))
    max_mag_difference = float(np.max(np.abs(magA - magB)))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
    for axis, image, title in zip(ax, [A, B], ["A: original", "B: shifted by (30, 30) pixels"]):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
        axis.set_xlabel("x (pixels)")
        axis.set_ylabel("y (pixels)")
    fig.suptitle("Problem 8 - spatial-domain images", fontsize=14)
    fig.savefig(OUT / "problem_8_spatial_images.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
    for axis, image, title in zip(ax, [magA, magB], [r"$|\hat A|$: log magnitude", r"$|\hat B|$: log magnitude"]):
        axis.imshow(image, cmap="magma")
        axis.set_title(title)
        axis.set_xlabel("centered frequency $u$")
        axis.set_ylabel("centered frequency $v$")
    fig.suptitle("Problem 8 - centered Fourier magnitudes", fontsize=14)
    fig.savefig(OUT / "problem_8_fourier_magnitudes.png", dpi=180)
    plt.close(fig)

    print(f"Problem 8 max log-magnitude difference: {max_mag_difference:.3e}")


def save_problem_9() -> None:
    rng = np.random.default_rng(8)
    n = 512
    t = np.arange(n)
    clean = 0.75 * np.sin(2 * np.pi * 5 * t / n) + 0.35 * np.sin(2 * np.pi * 13 * t / n)
    noise = 0.42 * np.sin(2 * np.pi * 145 * t / n) + 0.14 * rng.normal(size=n)
    noisy = clean + noise

    spectrum = np.fft.fft(noisy)
    freqs = np.fft.fftfreq(n)
    cutoff = 0.08
    low_pass_mask = np.abs(freqs) <= cutoff
    filtered_spectrum = spectrum * low_pass_mask
    recovered = np.fft.ifft(filtered_spectrum).real

    fig, ax = plt.subplots(2, 1, figsize=(10, 6.2), constrained_layout=True)
    ax[0].plot(t, clean, label="clean signal", linewidth=2)
    ax[0].plot(t, noisy, label="noisy signal", alpha=0.55, linewidth=0.9)
    ax[0].set_title("Problem 9 - one-dimensional signal with high-frequency noise")
    ax[0].set_xlabel("sample")
    ax[0].set_ylabel("amplitude")
    ax[0].legend(loc="upper right")
    ax[0].grid(alpha=0.25)
    ax[1].plot(t, clean, label="clean signal", linewidth=2)
    ax[1].plot(t, recovered, label="inverse FFT after low-pass filter", linewidth=1.5)
    ax[1].set_title(f"Fourier filtering: retain normalized frequencies |f| <= {cutoff}")
    ax[1].set_xlabel("sample")
    ax[1].set_ylabel("amplitude")
    ax[1].legend(loc="upper right")
    ax[1].grid(alpha=0.25)
    fig.savefig(OUT / "problem_9_denoising.png", dpi=180)
    plt.close(fig)

    rmse_noisy = float(np.sqrt(np.mean((noisy - clean) ** 2)))
    rmse_recovered = float(np.sqrt(np.mean((recovered - clean) ** 2)))
    print(f"Problem 9 RMSE noisy: {rmse_noisy:.4f}")
    print(f"Problem 9 RMSE recovered: {rmse_recovered:.4f}")


if __name__ == "__main__":
    save_problem_8()
    save_problem_9()
    print(f"Results written to {OUT}")
