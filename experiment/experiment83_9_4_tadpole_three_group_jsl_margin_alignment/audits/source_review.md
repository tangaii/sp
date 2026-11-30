# Experiment 83.9.4 source review

## Source identity

- Author repository `https://github.com/wanxixi11/SPromptGL`, commit `ba3b9446fa451fde6864d6555bdf324de0c4b64a`.
- SABER repository `https://github.com/tangaii/SPromptGL` was checked through the archived E83.9.3 source closure.
- Experiment repository `https://github.com/tangaii/sp`, E83.9.3 commit `948b4c4b10842107363421f54dde87093df75354`.
- E83.9.2 historical base is the local verified archive `/model/spromptgl/experiment/experiment83_9_2_tadpole_s02_fold2_cumulative_overlap`, recorded as commit `61116684`.
- The requested ABIDE path `/model/spromptgl/experiment/experiment_darg_jsl` is absent. The E83.9.3 sealed `sources/abide_jsl` archive was used and its hashes are retained in `sources/source_manifest.json`.

## Byte-inherited implementation

The following files are carried from the E83.9.3 source closure without mathematical edits to their DARG path. Their SHA256 values are recorded in `audits/method_fidelity.json` and `audits/training_seal.json`.

- `code/common/fidelity_model.py` for GFR, GraphLearn, GCN, CAM, RES, DARG graph support, Positive-DCR, signed relation, and the historical output head.
- `code/common/scmr_runtime.py` for the relation construction and DARG intervention runtime.
- `code/common/source_runtime.py` and the archived history-base source files for the locked source identity.
- `code/historical_runner.py` for the historical loss arithmetic, Paper-ALoss, warmup schedule, optimizer construction, RNG helpers, and author metric definitions.
- The archived ABIDE files under `sources/abide_jsl`, including the JSL controller, Jacobian, spectral split, caps, optimizer, and loss reference.

The author files were read at the exact author commit. In particular, `model.py` simple-2 emits classification loss in the first two `trn-loss-MF` fields and the unsquared author ALoss in the third field. E83.9.4 uses this verified interpretation.

## TADPOLE three-class adaptations

- CAM output is 240 dimensions.
- The archived spectral construction is fitted from each fold's original outer-training members and has 16 spectral plus 224 complementary dimensions.
- Native routing is a detached three-class Top-2 route over NC, MCI, and AD logits.
- Class-balanced reductions cover the three legal classes.
- Fold-local JSL legal membership and the A2/A3 residual mask are explicit tensors.
- A1 has no JSL or DPSL parameters, state entries, or optimizer entries.

## E83.9.4 new repair

For legal patients whose native argmax differs from the true label, the main, spectral-candidate, and complement-candidate margin gains now use the true-class margin. For native-correct legal patients, the historical detached Top-2 margin gain is retained. The JSL parameter structure, spectrum dimensions, caps, optimizer, loss weights, temperature, and routing are unchanged. ABIDE source code is not modified.

The runner now emits the author log's first two loss fields from the real classification loss and the third from the historical unsquared ALoss. JSL and DARG diagnostics remain in checkpoint history and independent audit files.

## Historical limitations retained by protocol

The locked protocol keeps all-data RFE, historical mean imputation, scaling before cross-validation, a transductive patient graph, and `val_idx == test_idx`. The 17 registered patients remain in the corresponding extended training members while originating from those folds' test sets. Every result containing those members is labeled `TRAIN_TEST_OVERLAP_CONTAMINATED` and is not described as an uncontaminated paper reproduction.
