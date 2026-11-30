# Experiment 83.9.5 source review

## Source identity

The formal runner copies the E83.9.3 execution closure at `/model/spromptgl/experiment/experiment83_9_3_tadpole_three_group_darg_jsl_ablation` before adding the six group mappings and registered Fold 8/9 memberships. The locked processed TADPOLE CSV SHA-256 is `0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc` and the split SHA-256 is `7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5`.

The requested paper and author-code references are the MICCAI 2025 paper PDF and the SPromptGL repository. The author historical commit `ba3b9446fa451fde6864d6555bdf324de0c4b64a` was identified. The requested SABER E83.9.3 commit `948b4c4b10842107363421f54dde87093df75354` is recorded in the manifest, but this server checkout does not contain that object and remote retrieval timed out. For executable provenance, each copied E83.9.3 source file is SHA-256 compared with the archived server experiment. This is a remote commit-object access limitation, not an unverified source substitution.

E83.9.4 was not used to source a model, optimizer, checkpoint, or loss. `code/jsl_tadpole.py` hashes identically to E83.9.3, including its original `jsl_loss` true-class-margin behavior. No E83.9.4 candidate-gain repair is present.

## Execution path

`load_data()` checks the CSV and split hashes and the 598 by 365 table identity. `fold_indices()` verifies disjoint original train/test membership and appends only the registered group additions returned by `added_indices()`. `legal_rows()` gives A2 the original training rows, A3 the extended training rows, and A1 no JSL scope. `allowed_mask()` isolates only newly added A2 rows, opens the A3 additions, and preserves the historical behavior for other test rows.

`prepare_fold()` seeds each trajectory with seed 0, builds the historical DARG model and optimizers, replays the first ten epochs using the historical warmup records, reparameterizes the gate after epoch 10, creates balanced relation pairs from the extended training members without changing global RNG, fits the JSL spectrum on the original legal training rows, then captures the exact pre-epoch-11 state. `initialise_jsl()` uses its isolated RNG scope.

`train_fold()` restores the captured RNG/model/optimizer state, extends DARG training membership at epoch 11, uses the E83.9.3 `jsl_loss` only for A2/A3, evaluates on the historical `val_idx == test_idx`, and saves Best only on a strict ACC improvement. `checkpoint_state()` stores model, optimizer, RNG, pair, JSL legal rows and residual mask. Independent replay uses `evaluation()` and the matching E83.9.3 JSL forward path.

## Method checks

A1 is physically DARG-only. Its prepared model state contains no JSL or DPSL object, its optimizer map has no DPSL optimizer, and its checkpoint has no JSL state. A2 and A3 retain the E83.9.3 JSL module and optimizer. A2 keeps its original 17-patient isolation mask and isolates the new registered rows. A3 retains its open supervision and residual mask.

DARG uses anchor index 4, initial gate probabilities `[0.1, 0.1, 0.1, 0.1, 0.1, 0.1]`, post-warmup target `[0.1, 0.1, 0.1, 0.1, 0.99, 0.1]`, gate scales 0.01, direct scale 0.02, GRL 0.03, relation BCE 0.05, conditional adversarial 0.01, preservation 0.01, and Paper-ALoss 0.01. Other optimizer, weight-decay, graph, and module wiring follow the E83.9.3 source closure.

JSL retains CAM240, original Top-2 routing, 16 spectral and 224 complementary dimensions, eight PCA and eight disease covariance directions, original-training-only spectrum fitting, controller widths 32/24, ridge 1e-4, shift cap 0.75, residual cap 0.08, shared gradient cap 0.001, and the historical AdamW configuration.

## Training and interpretation

The fixed table and split, full-data RFE, mean imputation, pre-CV standardization, transductive patient graph, `val_idx == test_idx`, and test-ACC Best selection are retained. The registered test patients are intentionally added to training for the specified folds. Every affected result is labeled `TRAIN_TEST_OVERLAP_CONTAMINATED` and measures overlap sensitivity only.
