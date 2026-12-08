<div align="center">

# 05 · U-Net with a Total-Variation Activation Layer

**MATH 473 · Homework 6 (group project)** · *Atharva Gupta & Lorenzo Collier*

*Replace the sigmoid with the solution of an entropy-plus-TV energy, unrolled as K projected dual-ascent steps. This turns a convex model into a differentiable segmentation layer.*

<img src="figures/batchnorm/test_predictions.png" width="88%">

<sub>Pet segmentation on held-out test images. Columns: input · ground truth · plain U-Net · TV-layer U-Net. Shown is the BatchNorm variant re-run (see Results).</sub>

</div>

---

### Problem
Binary foreground segmentation on Oxford-IIIT Pet (trimap classes {1, 3} = pet, 2 = background), resized to $96\times96$. Seeded splits: 256 train / 64 val / 128 test. Can a variational TV prior, built into the network as its output activation, give cleaner masks than a pointwise sigmoid?

### Method

**Backbone.** A 2-level U-Net (16→32→64 channels, skip connections, 1×1 head) maps an image to logits $o\in\mathbb R^{H\times W}$. It is trained with pixelwise BCE and Adam ($10^{-3}$) for 5 epochs.

**Activation as an energy minimizer.** With the negative binary entropy $H(u)=\sum_{ij}u_{ij}\log u_{ij}+(1-u_{ij})\log(1-u_{ij})$:

```math
u^{\star}=\arg\min_{0\le u\le1}\ -\langle o,u\rangle+H(u)+\lambda\,\mathrm{TV}(u),\qquad \mathrm{TV}(u)=\sum_{ij}\lVert(Du)_{ij}\rVert_2 .
```

For $\lambda=0$ this is solved pixelwise by $u^{\star}=\sigma(o)$, so **the sigmoid is the $\lambda=0$ special case.**

**Dualize TV.** $\mathrm{TV}(u)=\max_{p\in\mathcal P}\langle Du,p\rangle=\max_{p\in\mathcal P}-\langle u,\mathrm{div}\thinspace p\rangle$, with $\mathcal P=\lbrace\lVert p_{ij}\rVert_2\le1\rbrace$ and $\mathrm{div}=-D^{*}$. For fixed $p$ the inner problem is again a sigmoid:

```math
u(p)=\sigma\bigl(o+\lambda\,\mathrm{div}\,p\bigr),\qquad
q(p)=-\sum_{ij}\log\bigl(1+e^{(o+\lambda\,\mathrm{div}\,p)_{ij}}\bigr),\qquad
\nabla q(p)=\lambda\,D\,u(p).
```

**Unrolled projected gradient ascent** ($K=5$, $\lambda=0.2$, $`s=0.25/(1+\lambda^2)`$):

```math
p^{k+1}=\Pi_{\mathcal P}\bigl(p^k+s\lambda\,Du^k\bigr),\qquad
u^{k+1}=\sigma\bigl(o+\lambda\,\mathrm{div}\,p^{k+1}\bigr),\qquad
\Pi_{\mathcal P}(r)_{ij}=\frac{r_{ij}}{\max\lbrace1,\lVert r_{ij}\rVert_2\rbrace}.
```

$D$ uses forward differences with Neumann boundaries, and $\mathrm{div}$ is its exact negative adjoint, checked numerically by $\langle Du,p\rangle+\langle u,\mathrm{div}\thinspace p\rangle=0$. Every step is differentiable, so gradients flow back into the U-Net.

**Unit tests** (all pass): adjoint error $8.9\times10^{-15}$; $\lambda=0$ gives $z=o$ exactly; constant logits are unchanged; $\lVert p_{ij}\rVert\le1$ and $u\in[0,1]$; finite gradients.

### Results
Mean over the same 128 test images. Settings come from the checkpoint, and nothing is tuned on test data.

| Run | Model | IoU ↑ | Dice ↑ | TV density | ms / image (CPU) |
|---|---|---:|---:|---:|---:|
| **As submitted** (notebook outputs) | plain U-Net | 0.5555 | 0.7038 | 0.0185 | 20.3 |
| | TV-layer U-Net | 0.5430 | 0.6941 | 0.0194 | 29.1 |
| Re-run, same code (Dec 2026) | plain U-Net | 0.5618 | 0.7092 | 0.0220 | 4.6 |
| | TV-layer U-Net | 0.5543 | 0.7033 | 0.0177 | 7.5 |
| Re-run, **BatchNorm before ReLU** | plain U-Net | **0.6494** | **0.7766** | 0.0273 | 3.1 |
| | TV-layer U-Net | 0.6493 | 0.7764 | 0.0272 | 10.3 |

<img src="figures/training_curves.png" width="49%"> <img src="figures/test_predictions.png" width="49%">

<sub>Left: training curves (as submitted). Right: the submitted models' test predictions, which collapse toward a centered-box prior after 5 epochs on 256 images.</sub>

### Takeaways
- The TV layer is a principled, provably feasible generalization of the sigmoid. With $K=5$ unrolled steps the full forward pass costs about 1.4–3.4× the plain model's time per image.
- With this tiny budget (256 images, 5 epochs), the backbone's capacity to learn shape dominates. The submitted models learned little more than "pet in the middle", so the TV prior had nothing to clean up.
- **Batch normalization before each ReLU** (Conv → BN → ReLU) is the biggest single gain: IoU rose from 0.56 to 0.65, and the masks now follow the animal's outline. At that point the plain and TV-layer models tie. A larger $\lambda$ or more training is the natural next experiment.
- Re-runs differ slightly from the submitted numbers (CPU vs. Colab, library versions). The ordering is unchanged.

### Files
| Path | What |
|---|---|
| `HW6.ipynb` | notebook as submitted (problems 1–5, derivations in markdown, original outputs) |
| `HW6_batchnorm.ipynb` | same notebook with `Conv(bias=False) → BatchNorm2d → ReLU` in every block, executed on CPU for this repo |

### How to run
```bash
pip install -r requirements.txt     # torch/torchvision CPU wheels are fine
jupyter nbconvert --to notebook --execute --inplace HW6_batchnorm.ipynb   # a few minutes on CPU; downloads ~800 MB of data into ./data
python ../tools/export_notebook_figures.py HW6_batchnorm.ipynb figures/batchnorm
```

<sub>Group project: Atharva Gupta and Lorenzo Collier (Group 2). Per the partners' emails, Lorenzo drafted problems 1–2 and problems 3–5 were worked on together. The dataset is Oxford-IIIT Pet (Parkhi et al., 2012). It is downloaded at run time and not redistributed here; see its own license terms.</sub>
