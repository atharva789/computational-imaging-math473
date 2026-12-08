<div align="center">

# Computational Imaging · Math 473

### Variational models, Fourier analysis and learned priors for image reconstruction

**Atharva Gupta** · B.S. Computer Science & Applied Mathematics · Case Western Reserve University

*Coursework from MATH 473, Introduction to Mathematical Image Processing and Computer Vision (Prof. Weihong Guo, Fall 2026), rebuilt as five self-contained, runnable mini-posters.*

</div>

---

## Projects

| | Project | Core math idea | Headline result |
|:-:|---|---|---|
| <a href="01-image-basics-jacobi/"><img src="assets/thumbs/01.png" width="220"></a> | **[01 · Pixels as Arrays & Jacobi](01-image-basics-jacobi/)**<br><sub>HW1</sub> | Images as matrices; convolution and Sobel edges; Jacobi converges iff $\rho(D^{-1}(L+U))\lt 1$ | 3/3 systems solved, $\rho\le0.41$ |
| <a href="02-fourier-shift-filtering/"><img src="assets/thumbs/02.png" width="220"></a> | **[02 · Fourier Shift & Spectral Denoising](02-fourier-shift-filtering/)**<br><sub>HW2</sub> | Shift theorem: translation changes only the phase; ideal low-pass masks | $\lvert\hat u\rvert$ invariant to $10^{-13}$; RMSE 0.341 → 0.055 |
| <a href="03-tikhonov-deconvolution/"><img src="assets/thumbs/03.png" width="220"></a> | **[03 · Tikhonov Deconvolution](03-tikhonov-deconvolution/)**<br><sub>HW3</sub> | Circulant operators diagonalize under the DFT, giving a closed-form regularized inverse | 11.32 dB SNR at $\lambda=10^{-2}$ |
| <a href="04-tv-tgv-deblurring/"><img src="assets/thumbs/04.png" width="220"></a> | **[04 · TV vs. TGV with Chambolle–Pock](04-tv-tgv-deblurring/)**<br><sub>Midterm project · with Y. Kim & A. Lott</sub> | Saddle-point PDHG with an exact Fourier prox; second-order TGV removes staircasing | TGV MSE 10.8% below TV; ramp slope error $10^{-7}$ vs $10^{-3}$ |
| <a href="05-unet-tv-segmentation/"><img src="assets/thumbs/05.png" width="220"></a> | **[05 · U-Net with a TV Activation Layer](05-unet-tv-segmentation/)**<br><sub>HW6 · with L. Collier</sub> | Sigmoid = entropy-regularized argmin; add TV and unroll dual ascent as a layer | IoU 0.56 → 0.65 with BatchNorm before ReLU |

## The thread
Each project is an inverse problem $b = \mathcal A(u^{\star}) + \varepsilon$, solved by choosing a prior and an algorithm:

```math
\hat u \;=\; \arg\min_u\ \underbrace{\tfrac12\lVert\mathcal A u-b\rVert_2^2}_{\text{data fidelity}}\;+\;\underbrace{\mathcal R(u)}_{\text{prior}} .
```

The prior evolves from **none** (01–02) to **quadratic smoothness** (03), to **non-smooth sparsity of derivatives**, TV and TGV (04), and finally to a **prior embedded inside a neural network** (05). The algorithms evolve with it: closed-form FFT solves, then primal-dual splitting, then unrolled optimization trained end to end.

## Shared notation

| Symbol | Meaning |
|---|---|
| $u\in\mathbb R^{M\times N}$, $u^{\star}$ | image (estimate), ground truth |
| $b$, $\varepsilon$ | observed data, noise |
| $A$, $\hat H$ | blur (circular convolution) and its DFT symbol: $A=F^{*}\mathrm{diag}(\hat H)\thinspace F$ |
| $F$, $\hat u$ | 2-D discrete Fourier transform, $\hat u = Fu$ |
| $D_x, D_y$, $\nabla=(D_x,D_y)$ | forward differences (periodic or Neumann, as stated per project) |
| $\nabla^{*}=-\mathrm{div}$ | adjoint of the gradient: $\langle\nabla u,p\rangle=\langle u,\nabla^{*}p\rangle$ |
| $\lVert p\rVert_{2,1}=\sum_{ij}\lVert p_{ij}\rVert_2$ | isotropic mixed norm; $\mathrm{TV}(u)=\lVert\nabla u\rVert_{2,1}$ |
| $\mathcal E w=\tfrac12(\nabla w+\nabla w^{\top})$ | symmetrized gradient (TGV) |
| $\Pi_{\mathcal P}$ | pointwise projection onto $\lbrace\lVert p_{ij}\rVert\le\alpha\rbrace$ |
| $\tau,\sigma,\theta$ | primal and dual step sizes and the extrapolation of Chambolle–Pock |
| $\sigma(z)=1/(1+e^{-z})$ | logistic sigmoid (project 05) |
| SNR, MSE | $10\log_{10}\bigl(\lVert u^{\star}\rVert^2/\lVert u^{\star}-\hat u\rVert^2\bigr)$, $\tfrac1{MN}\lVert u^{\star}-\hat u\rVert^2$ |

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd 03-tikhonov-deconvolution && python run_experiment.py   # every folder has its own "How to run"
```
Every number in these READMEs comes from re-running the code in this repository or from the submitted notebooks' own outputs, and each README says which. `tools/export_notebook_figures.py` turns notebook outputs into the PNGs shown here.

## Credits
- **Course:** MATH 473, Case Western Reserve University, taught by Prof. Weihong Guo. Problem statements, the starter TV code and the lecture derivations are the course's. This repo contains only student solutions.
- **Collaborators:** project 04 is joint work with **Yechan Kim** and **Alexander Lott**, and project 05 is joint work with **Lorenzo Collier**. Contributions are noted in each README.
- **Data:** `camera` (scikit-image, CC0), Shepp–Logan phantom (course-provided `.mat`), Oxford-IIIT Pet (downloaded at run time). The photo in 01 is the one submitted with HW1.
