# TumorAdversarialExample

**Small, gradient-crafted perturbations that fool a competition-grade brain-tumor MRI segmenter into mis-drawing — or erasing — the tumor.**

<p align="center"><img src="U-Net/data/example_seg.png" width="620" alt="BraTS17 brain MRI with the whole-tumor / core / enhancing-core segmentation overlaid in green, yellow and red"></p>

This project takes Wang et al.'s cascaded anisotropic CNN — the MICCAI 2017 BraTS runner-up — and attacks it. Using CleverHans gradient methods repointed at the network's Dice segmentation loss, it crafts adversarial versions of multi-modal MRI scans and measures how far the tumor segmentation drifts, including a *targeted* attack that pushes the model toward predicting "no tumor."

## Features
- **Segmenter under attack:** the pretrained `MSNet` cascade (whole-tumor → tumor-core → enhancing-core, fused across axial/sagittal/coronal views) from Wang et al. 2017, built on NiftyNet + TensorFlow.
- **Four attack families** (`U-Net/attacks.py`, adapted from CleverHans): Fast Gradient Method (FGSM), Projected Gradient Descent, Momentum Iterative Method, plus Gaussian/Uniform noise as baselines.
- **Segmentation-aware, not classification:** attacks maximize NiftyNet's dense Dice `LossFunction` rather than a softmax label, so they target per-voxel tumor masks — in both untargeted and targeted (`y_target = 0`, "erase the tumor") modes.
- **Data & weights:** 4-channel BraTS 2015/2017 MRI (FLAIR, T1, T1Gd, T2); pretrained checkpoints ship in `U-Net/model15/` and `U-Net/model17/`.
- **Analysis tooling:** sweep perturbation size ε and plot the clean-vs-adversarial loss shift (`adversarial_dist.py`, `adversarial_boxplot.py`), or push adversarial scans through the full cascade and save the resulting NIfTI segmentations (`adversarial_test.py`).

## Run it
Commands run from `U-Net/` and need a local BraTS/TCGA dataset (see the `[data]` paths in each config) plus the committed checkpoints.

```bash
# Baseline: segment BraTS17 with the clean pretrained cascade
python test.py config17/test_all_class.txt

# Craft an attack and plot the clean-vs-adversarial loss distribution
# (the config picks method / eps / targeted — this one is the UniformNoise baseline)
python adversarial_dist.py kpa1config/train_wt_ax_adv.txt

# Push adversarial images through the full cascade and save the degraded segmentations
python adversarial_test.py kpa1config/test_wt_ax_adv.txt
```

Switch the attack by editing `method` in a config's `[adversarial]` block to `FastGradientMethod`, `ProjectedGradientDescent`, `MomentumIterativeMethod`, `GaussianNoise`, or `UniformNoise`.

## How it works
Each attack backpropagates the segmentation loss to the *input* MRI and nudges every voxel in the direction that most degrades the tumor mask, within an ε budget. Random noise of the same magnitude barely moves the loss — the contrast that motivates gradient-based perturbations:

<p align="center"><img src="U-Net/fig1.png" width="520" alt="Histogram of the change in segmentation loss under a targeted uniform-noise baseline, tightly centered at zero"></p>

*Targeted uniform-noise baseline (n=16,500): the loss change clusters at zero — random perturbations leave the segmenter essentially unharmed, unlike the gradient attacks that share this loss.*

---
Tech: Python 3.5, TensorFlow 1.x, NiftyNet, CleverHans, NumPy/SciPy. **Legacy stack** — TF1-era graph/session code and Python 3.5 artifacts, kept as a research prototype and not runnable on modern TF2 without a compat shim; a partial TF2 port of the segmenter (no attacks) lives in `UNetTf2/`. License: BSD-3-Clause (`U-Net/LICENSE.txt`); the segmentation model is © 2017–2018 University College London (Guotai Wang et al.). Not certified for clinical use.
