# greenAI

How much energy and carbon does it cost to train a small image classifier, and which training choices actually reduce it?

This repo trains a small CNN on Fashion-MNIST on a Google Colab T4 GPU, measures each run with [CodeCarbon](https://github.com/mlco2/codecarbon), and compares the baseline with several "green" variants. It started as a single-run demo (`Dry_Run.ipynb`, v1) and was redone with a fairer measurement method and repeated seeds (v2). The headline lesson is as much about measurement as about training: the v1 numbers ranked the options in the wrong order.

## What we learned

1. **Measure the right window, or the ranking is wrong.** The first epoch of every run includes graph tracing, compilation and cuDNN autotuning. On a T4 that is 11–20 s on every run, and around 40 s the first time a given model and precision are seen in a session, against under 1 s to 4 s for a normal epoch. Wrapped around the whole of `fit()`, a single tracker let that overhead dominate. In v1 it made mixed precision look like a 27% saving. Measured per epoch it saves 56–58%, consistently on every seed.

2. **The best result: small model + mixed precision + keep the best epoch (run F).** It used about 70% less energy than the baseline, with test accuracy of 0.881 ± 0.008 against the baseline's 0.896. That is a real but small accuracy cost of about 1.5 points.

3. **Mixed precision is the safest single change on a T4 (run D).** It cut whole-run energy by 46% (58% per epoch) and kept accuracy within about a point of the baseline (0.888 ± 0.007), with very little run-to-run variation. It changes one setting, not the model.

4. **Smaller models save energy but are unstable unless you keep the best epoch.** The small model alone (B), and the small model with mixed precision (E), saved 66–70%. Their final-epoch accuracy swung between 0.77 and 0.89 depending on the seed. Restoring the weights from the best validation epoch (F) fixed this at no extra energy: F matched or beat E on all 6 seeds, the spread fell from ±0.051 to ±0.008, and the worst run went from 0.774 to 0.871.

5. **Naive early stopping can silently produce a broken model (run C).** With `patience=2` on `val_accuracy`, one of three runs stopped after 3 epochs with 10.5% test accuracy, which is random guessing on 10 classes. Validation accuracy is very noisy in the first few epochs, probably because BatchNorm statistics are still settling (inferred; per-epoch history was not kept). When it did work, it saved 38%.

6. **The savings come from shorter training, not lower power.** The GPU averaged about 64 W in every configuration except the small mixed-precision ones (E and F), which averaged about 54 W because they do not keep the T4 busy.

7. **Where you train matters more than how.** The same baseline run trained in Sarawak (199 gCO2e/kWh) emits less than the best configuration trained in Peninsular Malaysia (740 gCO2e/kWh): 0.264 g against 0.307 g. In Norway it would be 0.040 g. No training change tested here comes close to a cleaner grid.

8. **Small differences are noise at this sample size.** With 3–6 seeds per configuration, accuracy gaps under about one point (for example F against D) are not distinguishable. Only report what survives the seed-to-seed spread.

## Results

Colab T4, Keras 3.15.1, TensorFlow 2.21.0, CodeCarbon 3.3.3. Energy is the measured whole-run total (both trackers). Runs that paid the first-time setup cost, and the one failed run, are excluded from the energy means. Accuracy averages every run that did not fail.

| Run | Change from baseline | Seeds | Energy (Wh) | Saved vs A | Saved per epoch | Test accuracy |
|---|---|---|---|---|---|---|
| A | baseline: CNN [64, 128, 256], 15 epochs | 3 | 1.327 | — | — | 0.896 ± 0.006 |
| B | small CNN [16, 32, 64] | 6 | 0.449 | 66% | 74% | 0.845 ± 0.033 |
| C | early stopping, patience 2 | 3 (1 failed) | 0.822 | 38% | 1% | 0.880 (2 runs) |
| D | mixed precision (`mixed_float16`) | 6 | 0.716 | 46% | 58% | 0.888 ± 0.007 |
| E | small CNN + mixed precision | 6 | 0.397 | 70% | 82% | 0.841 ± 0.051 |
| F | E + restore best validation epoch | 6 | 0.415 | 69% | 81% | 0.881 ± 0.008 |

At the forced Peninsular Malaysia grid intensity of 740 gCO2e/kWh, the baseline run emits about 0.98 gCO2e and run F about 0.31 gCO2e.

The same runs on other grids (gCO2e per training run):

| Grid (gCO2e/kWh) | A baseline | D mixed precision | F best |
|---|---|---|---|
| Peninsular Malaysia (740) | 0.982 | 0.530 | 0.307 |
| Singapore (471) | 0.625 | 0.337 | 0.195 |
| Sarawak (199) | 0.264 | 0.142 | 0.083 |
| France (56) | 0.074 | 0.040 | 0.023 |
| Norway (30) | 0.040 | 0.021 | 0.012 |

## Method

- **Data:** the first 20,000 Fashion-MNIST training images (10% held out for validation) and the first 5,000 test images.
- **Tracking:** CodeCarbon `OfflineEmissionsTracker`, sampling every second, with grid intensity forced to 740 gCO2e/kWh. A passive Keras callback runs two trackers in sequence: one for epoch 1 and one for epochs 2 to N. The callback never touches weights or optimizer state, so it cannot change accuracy.
- **Seeds and order:** `keras.utils.set_random_seed(seed)` before each model is built. The run order is rotated between seeds so that no configuration always runs first in the session. Configurations sharing a seed start from the same initialisation, so E and F form a paired comparison.
- **Average GPU power** is derived from the NVML energy counter (energy ÷ duration). CodeCarbon's own `gpu_power` field agrees within 1–4 W on windows of 14 s or more, but diverges on very short windows.
- **Run F** uses `EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True)`. On a 15-epoch run that never stops early, and Keras 3 restores the best weights at the end of training regardless. The best epoch is chosen on the validation split, never the test set.
- **First-time runs** are identified from the data: an epoch 1 more than twice as long as that configuration's median. That flagged three runs: A, D and E on seed 0.

## Limitations

- One GPU type (T4), one small dataset and one architecture family. Mixed precision gains depend on tensor cores and will be much smaller on hardware without them.
- 3–6 seeds per configuration. Accuracy is a single final evaluation on 5,000 images (about ±0.9 points sampling error on its own).
- Only GPU energy is metered; it is about 83% of the measured energy after epoch 1. CPU power is a CodeCarbon estimate (the Colab VM exposes no RAPL counters) and RAM is a fixed estimate.
- The per-epoch figures exclude epoch-1 overhead entirely, which every real run pays in part. They flatter the fast configurations; the whole-run column is the conservative comparison.
- Mixed precision with "restore best epoch" on the large model was not tested, so D and F are not fully like-for-like.
- One F run (seed 3) ran noticeably slower, most likely due to a slowdown on the Colab machine. It is included in the table, and excluding it moves F's saving from 69% to 70%.
- The grid intensities, and the car-distance equivalent used in the notebook (0.249 gCO2e per metre), are indicative values carried over from v1 and have not been sourced. The Gemini comparison uses Google's published median of 0.24 Wh per text prompt (August 2025). Cite sources for all of these before presenting the figures.

## Files

| Path | What it is |
|---|---|
| `Dry_Run.ipynb` | v1: the original single-run notebook, outputs kept as the record of that run |
| `greenai/dry_run_v2.py` | v2 notebook cells in Jupytext "percent" format (`# %%` marks each cell); paste into Colab or convert with `jupytext` |
| `greenai/results/dry_run_v2.jsonl` | All 30 v2 runs, one JSON object per run |
| `plan.txt` | Link to the CodeCarbon GitHub organisation |

## Reproducing

1. Open a Colab notebook with a T4 GPU runtime (Runtime → Change runtime type).
2. Copy the cells from `greenai/dry_run_v2.py` in order and run them. The runner cell performs one run per execution; run it once per entry in the schedule. It skips runs already completed in the session, so it is safe to re-run after an error.
3. The summary, table, scatter and grid cells at the end rebuild every figure above from the in-memory results.

Free Colab GPU quota is limited and sessions can disconnect. Save each printed result row as you go, the way `results/dry_run_v2.jsonl` was built.

## Possible next experiments

- Run D (large model, mixed precision) with "restore best epoch" to make the F comparison like-for-like.
- A safer early-stopping variant (`start_from_epoch=5` or higher patience) with per-epoch history recorded, to confirm the BatchNorm explanation.
- Repeat on a GPU without tensor cores, or on CPU, to show where mixed precision stops helping.
