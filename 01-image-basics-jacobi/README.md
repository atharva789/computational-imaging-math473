<div align="center">

# 01 · Pixels as Arrays & the Jacobi Iteration

**MATH 473 · Homework 1** · *Atharva Gupta*

*An image is a matrix: grayscale conversion, additive noise, convolution and Sobel edges, then a from-scratch Jacobi solver for Ax = b.*

<img src="figures/sobel_edges.png" width="32%"> <img src="figures/gaussian_noise.png" width="32%"> <img src="figures/random_kernel_blur.png" width="32%">

<sub>Sobel gradient magnitude · additive Gaussian noise (σ = 9) · convolution with a random 5×5 kernel</sub>

</div>

---

### Problem
Treat a photograph as a discrete signal $u\in\mathbb{R}^{m\times n}$ and apply the basic operators of imaging (point maps, noise, cropping, histograms, convolution and edge detection). Then implement a stationary iterative solver for a linear system.

### Method

**Point operations.** Grayscale is the channel mean $g_{ij}=\tfrac13\sum_{c}u_{ijc}$ and the negative is $1-g$.

**Noise model.** The degraded image is

```math
f = g + \eta,\qquad \eta_{ij}\overset{\text{iid}}{\sim}\mathcal{N}(0,\sigma^2),\quad \sigma = 9 .
```

**Convolution and edges.** A kernel $k$ acts by discrete 2-D convolution, $`(k\ast g)_{ij}=\sum_{s,t}k_{st}\thinspace g_{i-s,\thinspace j-t}`$. Edges come from the Sobel pair

```math
S_x=\begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix},\qquad S_y=S_x^{\top},\qquad
\lVert\nabla g\rVert_{ij}\approx\sqrt{(S_x\ast g)_{ij}^2+(S_y\ast g)_{ij}^2}.
```

**Jacobi iteration.** Split $A=L+D+U$ (strictly lower, diagonal, strictly upper) and iterate

```math
x^{(k+1)} = D^{-1}\bigl(b-(L+U)\,x^{(k)}\bigr).
```

The error obeys $e^{(k+1)}=T e^{(k)}$ with $T=-D^{-1}(L+U)$, so the iteration converges for every $x^{(0)}$ if and only if the spectral radius satisfies $\rho(T)\lt 1$. Strict diagonal dominance, $\lvert a_{ii}\rvert\gt \sum_{j\ne i}\lvert a_{ij}\rvert$, is a sufficient condition.

### Results

| Test system | $\rho(T)$ | Jacobi, 25 iters, vs `np.linalg.solve` |
|---|---|---|
| $3\times3$ diagonally dominant | 0.268 | PASS (`atol=1e-4`) |
| $2\times2$ diagonally dominant | 0.408 | PASS |
| $4\times4$ identity | 0 | PASS (exact after 1 step) |

<sub>Spectral radii computed for this README from the same matrices; PASS lines are the notebook's own output.</sub>

<img src="figures/original.png" width="24%"> <img src="figures/grayscale.png" width="24%"> <img src="figures/inverted.png" width="24%"> <img src="figures/crop.png" width="24%">

### Takeaways
- Every operation here is either a point map, a linear shift-invariant filter (convolution) or a nonlinear combination of filters (Sobel magnitude). That vocabulary carries through the rest of the course.
- Jacobi is the simplest splitting method. Its rate is set by $\rho(T)$: about 0.27 here, so each sweep cuts the error by roughly 4×.
- *Known quirk (left as submitted):* `plt.imread` returns 0–255 values, but the histogram cell bins on $[0,1]$, so `figures/histograms.png` shows only a sliver of the distribution.

### How to run
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace math_473_hw1.ipynb   # needs image.JPG next to it
python ../tools/export_notebook_figures.py math_473_hw1.ipynb figures \
  --names original,grayscale,inverted,gaussian_noise,crop,histograms,random_kernel_blur,sobel_edges
```
The noise and random-kernel cells are unseeded, so those two panels change from run to run.
