<div align="center">

# 04 · TV vs. TGV Deblurring with Chambolle–Pock

**MATH 473 · Midterm Project** · *Yechan Kim, Atharva Gupta, Alexander Lott*

*Second-order total generalized variation removes the staircasing of TV on smooth ramps and, at long horizons, reaches ≈10.8% lower MSE than TV on a blurred photograph.*

<img src="figures/camera_baseline_tuned_comparison.png" width="80%">

<img src="figures/ramp_staircasing_profiles.png" width="80%">

</div>

---

### Problem
Deblur $b = Au^{\star}$, where $A$ is periodic convolution with a $15\times15$ unit-sum Gaussian (nominal $\sigma=15$, nearly a box blur) and the data are noiseless, on a $128\times128$ `camera` image (scikit-image, CC0). TV favors piecewise-constant images and *staircases* smooth gradients. Does TGV fix this without losing edges?

### Method

**Models.** With isotropic $\lVert\cdot\rVert_{2,1}$ and the symmetrized gradient $\mathcal E w=\tfrac12(\nabla w+\nabla w^{\top})$:

```math
\textbf{TV:}\quad \min_u\ \tfrac12\lVert Au-b\rVert_2^2+\lambda\lVert\nabla u\rVert_{2,1}
```

```math
\textbf{TGV}^2\textbf{:}\quad \min_{u,\,w}\ \tfrac12\lVert Au-b\rVert_2^2+\alpha_1\lVert\nabla u-w\rVert_{2,1}+\alpha_0\lVert\mathcal E w\rVert_{F,1},\qquad \alpha_i=\lambda a_i .
```

The auxiliary field $w$ absorbs affine trends, so ramps cost only through $\mathcal E w$ (curvature) rather than through $\nabla u$.

**Saddle point.** With $K(u,w)=(\nabla u-w,\ \mathcal E w)$ and $F^{*}$ the indicator of pointwise balls $\mathcal P=\lbrace\lVert p_{ij}\rVert_2\le\alpha_1\rbrace$, $\mathcal Q=\lbrace\lVert q_{ij}\rVert_F\le\alpha_0\rbrace$:

```math
\min_{u,w}\ \max_{p\in\mathcal P,\ q\in\mathcal Q}\ \langle\nabla u-w,\,p\rangle+\langle\mathcal E w,\,q\rangle_F+\tfrac12\lVert Au-b\rVert_2^2,
\qquad K^{\ast }(p,q)=\bigl(\nabla^{\ast }p,\ \mathcal E^{\ast }q-p\bigr).
```

**Chambolle–Pock (PDHG) updates** ($\theta=1$):

```math
p^{k+1}=\Pi_{\mathcal P}\bigl(p^k+\sigma(\nabla\bar u^k-\bar w^k)\bigr),\qquad
q^{k+1}=\Pi_{\mathcal Q}\bigl(q^k+\sigma\,\mathcal E\bar w^k\bigr),
```

```math
\hat u^{k+1}=\frac{\widehat{u^k-\tau\nabla^{\ast }p^{k+1}}+\tau\,\overline{\hat H}\,\hat b}{1+\tau\lvert\hat H\rvert^2},\qquad
w^{k+1}=w^k+\tau\bigl(p^{k+1}-\mathcal E^{\ast }q^{k+1}\bigr),
```

```math
\bar u^{k+1}=2u^{k+1}-u^k,\qquad \bar w^{k+1}=2w^{k+1}-w^k,
```

with pointwise projections $`\Pi(r)_{ij}=r_{ij}/\max\lbrace1,\lVert r_{ij}\rVert/\alpha\rbrace`$. The data prox is **exact** in Fourier space, since $A=F^{*}\mathrm{diag}(\hat H)F$.

**Step sizes (convergence).** PDHG needs $\tau\sigma\lVert K\rVert^2\lt 1$. Using $\lVert\nabla\rVert^2\le8$ and $\lVert\mathcal E\rVert^2\le8$,

```math
\lVert K(u,w)\rVert^2\le 8a^2+2\sqrt8\,ac+9c^2\ \Rightarrow\ L^2=\lambda_{\max}\begin{bmatrix}8&\sqrt8\\ \sqrt8&9\end{bmatrix}=\frac{17+\sqrt{33}}{2}\approx11.372,
```

so $\tau=\sigma=0.99/L\approx0.2936$ ($\tau\sigma L^2=0.9801$). The TV variant (data dual $y$, $`K=(A,\nabla)`$) uses $L^2=\max\lvert\hat H\rvert^2+8=9$, giving $\tau=\sigma=0.33$. Discrete adjoints are verified numerically.

**Tuning.** Seeded random search (16 trials × 2,000 iterations, seed 473, plus a TV $\lambda$ grid), refinement of the top 3 at 6,000 iterations, then the winners extended to 30,000 iterations. Ground truth is used for selection (oracle tuning).

### Results
All numbers below come from re-running `src/run_experiment.py` and `src/extended_checks.py` on this machine. They match the submitted report.

| Method | Weights | Iters | MSE ↓ | SNR (dB) ↑ |
|---|---|---:|---:|---:|
| Blurred input | — | — | 0.04225 | 9.02 |
| TV baseline | $\lambda=10^{-2}$ | 6,000 | 0.006152 | 17.39 |
| TGV baseline | $\lambda=10^{-2},\ a_1=1,\ a_0=2$ | 6,000 | 0.009248 | 15.62 |
| TV tuned | $\lambda=10^{-4}$ | 6,000 | 0.003016 | 20.48 |
| TGV tuned | $\lambda=6.39\times10^{-5},\ a_0=3.55$ | 6,000 | 0.003020 | 20.48 |
| TV tuned | same | 30,000 | 0.002546 | 21.22 |
| **TGV tuned** | same | 30,000 | **0.002271** | **21.72** |

**Staircasing test** (affine ramp, row 30, tuned weights):

| Method | slope RMSE | flat-step fraction |
|---|---:|---:|
| TV | $3.58\times10^{-3}$ | 1.2% |
| **TGV** | $\mathbf{4.5\times10^{-7}}$ | **0%** |

<img src="figures/camera_tgv_extended_metrics.png" width="49%"> <img src="figures/camera_line_profiles.png" width="49%">

### Takeaways
- At 6,000 iterations the tuned methods tie. TGV converges more slowly but keeps improving, and at 30,000 iterations it reaches **10.8% lower MSE** than TV.
- On ramps TGV is essentially exact, while TV's forward slope oscillates (visible staircasing). This is the qualitative gap TGV was designed to close.
- A direct noiseless FFT inverse recovers $u^{\star}$ to round-off (max error $7.8\times10^{-13}$). The residual softness in TV and TGV is therefore regularization bias, not an operator or sign bug.
- *Scope:* one image, one blur, noiseless data and oracle tuning. These are not general claims.

### Files
| Path | What |
|---|---|
| `src/deblur.py` | operators $`\nabla,\nabla^{\ast},\mathcal E,\mathcal E^{\ast}`$, exact Fourier prox, PDHG for TV and TGV |
| `src/run_experiment.py` | baselines, random search, refinement, ramp test → `figures/`, `data/all_trials.csv` |
| `src/extended_checks.py` | 30,000-iteration extensions → `*_extended_*` figures, `data/extended_summary.json` |
| `src/build_report*.py` | LaTeX report builders (need the report's `sections/` sources, which are not included) |
| `midterm_notebook.ipynb` | notebook as submitted: TV-only $\lambda$ sweep on a JPEG (`compromise.jpg`, not included). Its figures are in `figures/submitted_notebook/` |

### How to run
```bash
pip install -r requirements.txt
cd src
python run_experiment.py      # ~4 min on 8 CPU cores
python extended_checks.py     # ~2 min
```

<sub>The TV and TGV formulation and dual projection follow Dr. Weihong Guo's MATH 473 lectures. TV is from Rudin–Osher–Fatemi (1992), TGV from Bredies–Kunisch–Pock (2010) and PDHG from Chambolle–Pock (2011). This is a group project, and authorship is as listed in the submitted report.</sub>
