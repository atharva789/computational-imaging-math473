<div align="center">

# 03 · Tikhonov Deconvolution by Fourier Diagonalization

**MATH 473 · Homework 3 (Problem 4)** · *Atharva Gupta*

*Periodic blur and periodic finite differences are both diagonalized by the 2-D DFT, so the regularized inverse problem has a closed-form solution in one FFT.*

<img src="figures/input_triptych.png" width="88%">

<img src="figures/reconstruction_best.png" width="58%"> <img src="figures/lambda_sweep.png" width="40%">

</div>

---

### Problem
Recover a $256\times256$ Shepp–Logan phantom $u$ from $b = Au + \varepsilon$. Here $A$ is circular convolution with a $5\times5$ Gaussian PSF ($\sigma=3$, placed in the upper-left corner, periodic boundaries) and $\varepsilon\sim\mathcal N(0,\thinspace 0.03^2)$ (seed 473).

### Method

**Variational model** with a smoothness (gradient-energy) penalty:

```math
\min_u\ \frac12\lVert Au-b\rVert_2^2+\lambda\left(\lVert D_1u\rVert_2^2+\lVert D_2u\rVert_2^2\right),
```

where $D_1, D_2$ are periodic backward differences.

**Diagonalization.** Every circulant operator is $F^{*}\thinspace \mathrm{diag}(\hat{\cdot})\thinspace F$, with symbols

```math
\hat A(k,\ell)=\mathrm{DFT}(\text{PSF})(k,\ell),\qquad
\lvert\hat D_1\rvert^2+\lvert\hat D_2\rvert^2=4\sin^2\!\frac{\pi k}{N_r}+4\sin^2\!\frac{\pi \ell}{N_c}.
```

**Closed form.** The normal equations $(A^{\top}A+2\lambda(D_1^{\top}D_1+D_2^{\top}D_2))u=A^{\top}b$ decouple per frequency:

```math
\hat u(k,\ell)=\frac{\overline{\hat A(k,\ell)}\;\hat b(k,\ell)}{\lvert\hat A(k,\ell)\rvert^2+2\lambda\left(4\sin^2\frac{\pi k}{N_r}+4\sin^2\frac{\pi\ell}{N_c}\right)} .
```

The factor 2 is there because the data term carries $\tfrac12$ and the penalty does not. The penalty symbol vanishes only at DC, where $\hat A(0,0)=1$, so the denominator is positive for every $\lambda\gt 0$.

**Metrics.** $\mathrm{SNR}=10\log_{10}\bigl(\lVert u^{\star}\rVert^2/\lVert u^{\star}-\hat u\rVert^2\bigr)$ and $\mathrm{MSE}=\tfrac{1}{N}\lVert u^{\star}-\hat u\rVert^2$.

### Results
Reproduced exactly by `run_experiment.py` (identical to the submitted `results.csv`):

| $\lambda$ | SNR (dB) | MSE |
|---|---:|---:|
| $10^{-6}$ | −17.91 | 3.745 |
| $10^{-4}$ | −2.67 | 0.1122 |
| $\mathbf{10^{-2}}$ | **11.32** | **0.00448** |
| $10^{0}$ | 8.07 | 0.00946 |
| $10^{2}$ | 3.03 | 0.0302 |

### Takeaways
- Small $\lambda$ divides noise by near-zero $\lvert\hat A\rvert$ at high frequencies and blows up (negative SNR). Large $\lambda$ over-smooths. The sweet spot here is $\lambda\approx10^{-2}$.
- The quadratic penalty is linear and fast, but it blurs edges. That limitation motivates the TV and TGV models in [04](../04-tv-tgv-deblurring/).

### How to run
```bash
pip install -r requirements.txt
python run_experiment.py            # results.csv, experiment_summary.txt, figures/input_triptych.png, figures/reconstruction_best.png
python plot_sweep.py                # figures/lambda_sweep.png
python run_experiment.py --lambdas 1e-7,1e-5,1e-3,1e-1,1e1   # try another sweep
```
