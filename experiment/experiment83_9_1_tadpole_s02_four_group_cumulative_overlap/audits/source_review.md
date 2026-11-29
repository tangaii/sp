# E83.9 source review

## References and evidence

The requested MICCAI paper and the three repositories were recorded as references for this experiment. The executable source evidence used for the implementation is the frozen local copy under `/model/spromptgl/experiment/DPSL` and the archived E83.8.5.2-S02 copy under this experiment directory. No public repository checkpoint was substituted.

## ABIDE historical implementation

The function-level behavior was checked in `/model/spromptgl/experiment/DPSL/code/history_fold2_3/cumulative.py`.

- `setup` at lines 59–140 appends registered rows after the original training array, keeps the original test array, creates the 4096 relation pairs through the historical sampler, checks the 2048/2048 balance, and asserts unchanged RNG.
- The same function keeps G1 legal DPSL rows at the historical set and uses the expanded rows for G2. G1 sets `module.spectrum.allowed` false only for the exposed rows. G2 rebuilds the reference bank from the expanded legal rows.
- `checked_mask` at lines 142–150 checks the five residual components and exact enhanced-CAM equality for G1. It checks that G2 has no disabled rows and produces finite enhanced CAM.
- `engine` at lines 152–185 wraps both train and evaluation forwards and verifies that EMA uses the registered legal rows.

The earlier single-fold implementation in `/model/spromptgl/experiment/DPSL/code/vendor/history/experiment82_4_6_10_fold8_dual_asd/core.py` was also checked.

- `setup` at lines 80–182 appends rows in order, preserves the original test and legal arrays, checks the historical pair sampler and RNG identity, and records class and pair counts.
- `check_mask` at lines 185–193 checks the residual components and exact native-CAM recovery for the masked rows.
- `engine` at lines 196 onward injects these checks into the train and evaluation paths.

## S02 and TADPOLE runtime

The archived E83.8.5.2-S02 runner was copied into `code/run_e8385.py`. Its `prepare_warmup` function runs the original ten warmup epochs and verifies the real B0/S02 warmup records. E83.9 adds the explicit epoch-10 boundary in `inject_registered_scope`. This function regenerates the historical relation pairs from the extended members without reseeding, recomputes DPSL statistics from the same warmup CAM on the registered legal set, and attaches the registered residual mask.

`FidelityModel.forward` now receives `train_idx` for DARG and main classification supervision plus a separate `dpsl_idx` for DPSL objectives. `fit_spectral_statistics` and `fit_reference` consume only the supplied legal rows. `scmr_runtime.make_scmr` sets `spectrum.allowed` false only for G1's designated added rows. The TADPOLE CAM width is 240 and the six modality dimensions are 145/148/3/36/24/9.

The fold audit retains per-modality edge-support, signed-edge, Gate, and message statistics. Dense diagnostic tensors remain in Best/Latest checkpoints and are not expanded into JSON arrays. G1 training used the original pre-training seal. The G2 run uses a supplementary group seal created after G1 had completed and before G2 starts, because this audit-only serialization correction was made after the first two folds had reached Latest.

## Identity and limitations found before implementation

Before these E83.9 edits, the copied runner still identified itself as E83.8.5.2, had no G1/G2 registration, never injected members at epoch 10, used one train index for DPSL objectives, and called `make_scmr` with an empty exclusion list. Those were implementation gaps found and corrected inside this experiment directory. The root model code, historical experiments, raw data, and historical checkpoints were left unchanged.

## S02 identity

The real S02 reference is `/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/groups/S02`. Fold 7 Best SHA256 is `cb6289cfb831c6c7e3d27047b879a55f475ca6a310a159d79a624ea547fb21a5`. Fold 10 Best SHA256 is `2e7edc8f565460064da0fd9657a9a846cd9a376d6103a77eee9661a050f34841`. The locked data SHA256 is `0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc` and the split SHA256 is `7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5`.



## E83.9.1 extension audit

This experiment reuses the sealed E83.9 runner and its upstream snapshots. The only new training path is Fold 4. A1/A2 append 269, 323, 356, 557. B1/B2 append 323, 356, 557. The group specific scope is encoded in the new configs and `run_e8385.py` uses the group scoped registration helper. Historical Fold 7 and Fold 10 outputs are inherited from the E83.9 G1/G2 directories after SHA verification. No historical checkpoint is reconstructed from CSV.
