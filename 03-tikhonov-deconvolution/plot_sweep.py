"""Plot the lambda sweep stored in results.csv (written by run_experiment.py)."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
rows = list(csv.DictReader((root / "results.csv").open()))
lam = [float(r["lambda"]) for r in rows]
snr = [float(r["snr_db"]) for r in rows]
mse = [float(r["mse"]) for r in rows]
fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
ax.semilogx(lam, snr, "o-", color="tab:blue", label="SNR (dB)")
ax.set_xlabel(r"regularization weight $\lambda$")
ax.set_ylabel("SNR (dB)", color="tab:blue")
ax.grid(alpha=0.3, which="both")
ax2 = ax.twinx()
ax2.loglog(lam, mse, "s--", color="tab:red", label="MSE")
ax2.set_ylabel("MSE", color="tab:red")
best = max(range(len(snr)), key=snr.__getitem__)
ax.annotate(f"best $\\lambda$={lam[best]:g}\n{snr[best]:.2f} dB", (lam[best], snr[best]),
            textcoords="offset points", xytext=(12, -28))
ax.set_title("Tikhonov deconvolution: bias-variance trade-off in $\\lambda$")
fig.savefig(root / "figures" / "lambda_sweep.png", dpi=160)
print("saved figures/lambda_sweep.png")
