<div align="center">

# 02 · Fourier Shift Invariance & Spectral Denoising

**MATH 473 · Homework 2 (Problems 8–9)** · *Atharva Gupta*

*A circular shift changes only the phase of the DFT, and an ideal low-pass mask removes out-of-band noise.*

<img src="figures/problem_8_fourier_magnitudes.png" width="49%"> <img src="figures/problem_9_denoising.png" width="49%">

</div>

---

### Problem
**(8)** Shift an image by $(30,30)$ pixels and compare the centered DFT magnitudes. **(9)** Recover a two-tone signal buried under a high-frequency tone plus white noise by filtering in the Fourier domain.

### Method

**2-D DFT and the shift theorem.** For $u\in\mathbb{R}^{M\times N}$,

```math
\hat u(k,l)=\sum_{m=0}^{M-1}\sum_{n=0}^{N-1}u(m,n)\,e^{-2\pi i\left(\frac{km}{M}+\frac{ln}{N}\right)} .
```

A circular shift $v(m,n)=u(m-m_0,\thinspace n-n_0)$ (indices mod $M,N$) multiplies the spectrum by a unimodular phase:

```math
\hat v(k,l)=e^{-2\pi i\left(\frac{k m_0}{M}+\frac{l n_0}{N}\right)}\,\hat u(k,l)\quad\Longrightarrow\quad \lvert\hat v\rvert=\lvert\hat u\rvert .
```

**Ideal low-pass filtering.** With signal $x=s+\eta$ and $n=512$ samples,

```math
s(t)=0.75\sin\!\left(\tfrac{2\pi\cdot5t}{n}\right)+0.35\sin\!\left(\tfrac{2\pi\cdot13t}{n}\right),\qquad
\eta(t)=0.42\sin\!\left(\tfrac{2\pi\cdot145t}{n}\right)+0.14\,\xi_t,\ \ \xi_t\sim\mathcal N(0,1),
```

keep only normalized frequencies $\lvert f\rvert\le f_c=0.08$:

```math
\hat x_{\text{rec}}(f)=\mathbf 1_{\lbrace\lvert f\rvert\le f_c\rbrace}\,\hat x(f),\qquad x_{\text{rec}}=\operatorname{Re}\,\mathcal F^{-1}\hat x_{\text{rec}} .
```

The signal tones sit at $5/512\approx0.010$ and $13/512\approx0.025$, the interfering tone at $145/512\approx0.283$. The mask passes the signal, removes the tone and keeps only about 16% of the white-noise band.

### Results

| Quantity | Value |
|---|---|
| $\max\thinspace \lvert\log(1+\lvert\hat A\rvert)-\log(1+\lvert\hat B\rvert)\rvert$ (shift test) | $9.66\times10^{-14}$ (round-off) |
| RMSE, noisy vs clean | 0.3410 |
| RMSE, recovered vs clean | **0.0547** (6.2× lower) |

<img src="figures/problem_8_spatial_images.png" width="70%">

### Takeaways
- The DFT magnitude is translation-invariant, and all positional information lives in the phase. This is why a spectrum alone can't localize objects.
- When signal and noise occupy disjoint bands, a hard spectral mask is near-optimal. In-band white noise is untouched, which is the residual 0.055 RMSE.

### How to run
```bash
pip install -r requirements.txt
python experiment.py      # writes figures/*.png and prints the numbers above (seeded)
```
