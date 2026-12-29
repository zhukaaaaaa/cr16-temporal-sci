# Reconstructing 16 video frames from one coded measurement

A compact PyTorch implementation of the ungated temporal correction model from my snapshot compressive imaging project at Westlake University.

**Question.** Can a network add temporal detail without changing the measurement recorded by the camera?

![Model architecture](architecture.svg)

## Model

The input is a single coded image and 16 masks. At each pixel, the camera sums the masked frames over time. We start with a simple reconstruction that repeats the measurement divided by the sum of the masks. This requires positive mask sums.

A 3D CNN with three residual blocks takes the initial estimate and masks as two channels. It predicts a correction across time and space. Projecting away the component along the mask vector keeps the correction nearly invisible to the camera operator.

    baseline = y / sum(mask)
    correction = raw - mask * sum(mask * raw) / (sum(mask ** 2) + eps)
    reconstruction = baseline + correction

All sums run over the 16 frames. The final layer starts at zero, so the initial output equals the baseline.

The model takes a measurement of shape `[B,H,W]` and masks of shape `[16,H,W]` or `[B,16,H,W]`. The output has shape `[B,16,H,W]`. The predictor uses 32 channels and three residual blocks with 3 × 3 × 3 kernels.

## Run the CPU check

In a Python environment with pip, run

    python -m pip install -r requirements.txt
    python check.py

The check generates synthetic data and performs one Adam update. It checks that the correction becomes nonzero and the reconstructed video still produces the original measurement within a tolerance of 2e-5. No data download or trained weights are needed.

## Recorded DAVIS validation results

The original experiment evaluated 972 overlapping windows from 18 validation sequences. Each sequence counts once in the summary. See [validation.csv](validation.csv) for the per-sequence figures.

| Measure | Result |
| --- | ---: |
| Sequences with higher PSNR | 16 / 18 |
| Median sequence PSNR change | +0.80 dB |
| Sequences with higher SSIM | 10 / 18 |

![PSNR and SSIM changes for all 18 validation sequences](validation.svg)

Run `python figures.py` to verify the PSNR deltas, print the sequence statistics and regenerate both figures using only the Python standard library. The CSV records global PSNR within each sequence and changes in mean per-frame SSIM. The validation run used 128 × 128 patches and seed 3407.

On the sheep sequence, PSNR dropped from 28.39 to 23.67 dB. Preserving a measurement alone cannot guarantee an accurate video. On a scene where the initial estimate is already strong, a learned correction can make the result worse.

These are historical validation measurements against the repeated-frame baseline, not held-out test results. The synthetic check only verifies model behavior. Reproducing the reported metrics requires the original training setup, masks, video splits and checkpoint, which are outside this standalone example.

## Scope

The model and its measurement helpers were extracted from `train_cr16_temporal_nullspace_mvp.py` and `train_cr16_nullspace_mvp.py` in the local research workspace. The standalone version removes dependencies on the training and deployment scripts. It does not bundle EfficientSCI, MobileSCI, Jetson deployment assets or DAVIS frames.


## Research context

Zhuldyz Bagybek · Research internship, Westlake University · 2026

The original workspace extended [EfficientSCI (Wang et al., CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/Wang_EfficientSCI_Densely_Connected_Network_With_Space-Time_Factorization_for_Large-Scale_Video_CVPR_2023_paper.html). The comparison above uses the repeated-frame baseline defined here. It does not benchmark against EfficientSCI or MobileSCI.
