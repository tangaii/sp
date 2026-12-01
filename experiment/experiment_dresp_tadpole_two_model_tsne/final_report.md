# DReSP TADPOLE Two-Model t-SNE Visualization

## A. STATUS

`COMPLETE_AUDITED`

The experiment finished with 20 of 20 feature sets, 460 of 460 formal records, 200 of 200 scan records, 230 of 230 Formal PNG files, 220 of 220 Paired PNG files, and 100 of 100 Scan PNG files. The audit has 127 checks and every check is `PASS`. Every result carries the disclosure label `TRAIN_TEST_OVERLAP_CONTAMINATED`.

## B. 实际目录与 GPU

The only authoritative output root is `/model/spromptgl/experiment/experiment_dresp_tadpole_two_model_tsne`. The initial `/data/adodas/SPromptGL-main/experiment/experiment_dresp_tadpole_two_model_tsne` mount returned OSSFS errno 5 during a write probe. The completed directory was migrated with `cp -a` and verified byte for byte across 1,529 files and 485,018,225 bytes with zero SHA256 mismatches. The former `/data` directory is retained as a read-only migration source.

The execution device was one PPU-ZW810E with 98,304 MB reported memory. No neural network training was started.

## C. ABIDE final t-SNE 源码核查

The two path lookup checked `/data/adodas/SPromptGL-main/experiment` and `/model/spromptgl/experiment` for the ABIDE five-model experiment and every requested E83 history name. The local ABIDE staging directory exists under `/data` and contains the requested four files, but it is marked non-authoritative and differs from the fixed source in three code or config files. The method authority is therefore the verified GitHub checkout at commit `c972372b7d57ce1c5fd83bc1cb7d82df8ea6261d`.

The fixed method files are stored in `references/abide_c972372/`. The audit verified the fixed `config.json`, `code/run_experiment.py`, `code/audit.py`, and `results/report.md` source identities. The ABIDE historical 871-person feature, checkpoint, and image artifacts were not used. The TADPOLE run inherited the ABIDE StandardScaler and PCA50 pipeline, C5 t-SNE settings, Method A post-hoc transform, Method B precomputed-distance t-SNE, N1 and N2 permutation design, Fold 7 and Fold 8 scan ranges, metric definitions, and audit structure.

## D. TADPOLE 两模型源码身份

SPromptGL uses the complete E28-E0 Original SPromptGL model from E83.4-G1. The forward path preserves GFR, CAM, PEN, RES, and the original classification flow. CAM240 is taken before the final classification head.

DReSP uses the complete E83.9.2-G2 model group `G4_E82_4_6_10_G1`. The forward path preserves GFR, CAM, PEN, RES, Positive-DCR, signed relation, double gate, COGNITIVE_TEST anchor, MMGPL-12, DARG, DPSL, CAM240 enhanced residual, graph learning, and transductive inference. The residual branch was not disabled for the formal feature.

## E. 十折 checkpoint 身份与回放

The selected checkpoints and their full SHA256 values are recorded in `source_manifest.json` and below.

| Fold | SPromptGL E83.4-G1 SHA256 | DReSP E83.9.2-G2 SHA256 |
|---:|---|---|
| 1 | `cd220501f916571a64badeaced4fcce6dab0872a56b05270a16fe1a161abe307` | `e2e85af1b5eaca15fd042b3fd6c15c83c60c507833b723ad630028a29719160d` |
| 2 | `bd64c5a76058b5c633fb896fbac65ebe43b5d247fd6c0952160632c4e369b832` | `f9608f6d2ace70e563f9d0f8455516640ef7e330a1f86f97db7b4e2c17c5a90a` |
| 3 | `2878561ad6300a30362c3f4cb1566cb84489e10489ed63c8f26f7c05e929eb57` | `a3232954dbbac68ec34b919d17d5b1052fd38309a0e519a939a207edaf8a6954` |
| 4 | `f983e86195479af2773307cc0bb64469cfa7dcdda78c1a9d4ce99287857e16ef` | `cbef60b45f59c36d3e0975d4e2fc34c0bbb49cfaf828585ab14212158c9f138d` |
| 5 | `d9656cfe512b5c1a2100199fd39ebcca7e3e5032d197267b44d4a746a876a256` | `860483ac09c1d788a52ab25a7aff3c2a94931f4e796bb115967faf5c03acde21` |
| 6 | `8fc18e28b537177a3e40f41089d3d542783027eadbc8015aeb29415c917d7777` | `4a3e97e03d93b952a777d845b06f0ae8e03fc3bf6661133e152244fc31658f0b` |
| 7 | `bebdd0548e4b53bf365fb3da8660bbfaad4d75d469b9506536f59c6780049b73` | `318418034b3ceb328a095868a6e5040c2c3dff9accd12513d228d3acd7579dda` |
| 8 | `79f20b3ad0bca71f9be29a02e06fa04ba28ec675a9038650c3b069d2732328ea` | `15416341ec2467818966a9171470e90c67356635746f6a05bbd21147392b7174` |
| 9 | `ca92a4b41e68b88235cc5aa72640d753916ef9493369fcf777165d8012c7269d` | `7ebf433b5b9167e69fac06035836d4a85c36f044f65ccefc828ef3db85ef2b04` |
| 10 | `fbc5c0533e381a141900660f6f6d28a8a227523a5616193d34fb7d1861f21e30` | `a1f6d68e386657cd288fee8bf5a2d4530d9d7d48ed8d36205e9d578533a03a17` |

SPromptGL E83.4-G1 provides the locked historical reference metrics ACC `87.1271 ± 5.1061%`, AUC_original `90.1564 ± 3.3456%`, and 521 of 598 OOF correct predictions. The ten checkpoint state dictionaries, canonical train and test members, best epochs, replay predictions, hard AUC values, and OOF count passed the provenance audit. E83.3 corroborates the same ten checkpoint bytes. The candidate under `/model/spromptgl/experiment/experiment83_tadpole_four_group_comparison/G1_E28_E0` has different SHA256 values and was excluded.

DReSP E83.9.2-G2 was traced through E83.9.1-A2 and the earlier S02 and E83.8.5.2 protocol artifacts. Folds 1, 3, 5, 6, 8, 9, and the inherited portions of 7 and 10 match the recorded E83.9.1 sources. Fold 4 is a direct verified E83.9.2 source because its A2 record has no inheritance entry. Fold 2 is the formal E83.9.2 extension with its B0 warmup reference. All ten DReSP replay records passed.

## F. 数据身份与历史重叠

The locked data has 598 patients, 365 input dimensions, modal dimensions `145/148/3/36/24/9`, and class counts NC 209, MCI 315, and AD 74. The data SHA256 is `0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc`. The ten-fold split SHA256 is `7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5`.

The historical E83.9.2-G2 train, test, DPSL legal supervision, graph, and checkpoint protocol was preserved. The 17 cumulative training-test overlaps are listed here.

| Fold | CSV 1-based rows | 0-based indices |
|---:|---|---|
| 2 | 340, 457, 510 | 339, 456, 509 |
| 4 | 270, 324, 357, 558 | 269, 323, 356, 557 |
| 7 | 255, 342, 445, 449, 542, 543 | 254, 341, 444, 448, 541, 542 |
| 10 | 310, 366, 559, 574 | 309, 365, 558, 573 |

The overlap is part of the historical model identity. No patient was removed, no split was recreated, and no new training process consumed a test label. All reported findings are restricted by `TRAIN_TEST_OVERLAP_CONTAMINATED`.

## G. CAM240 真实提取

Each of the two models was replayed on all 598 patients in each of ten folds. The resulting 20 NPZ files each contain a `(598, 240)` feature array, patient identifiers, true labels, train and test indices, checkpoint SHA256, logits, probabilities, and predictions. Fold order and patient order match the locked sample ID file.

SPromptGL uses `native_cam` as the formal CAM240. DReSP stores `native_cam`, `residual_cam`, and `enhanced_cam`. Every DReSP formal coordinate and metric uses `enhanced_cam = native_cam + residual_cam`. The residual-off replay recovers the native feature and logits. All arrays are finite and models were evaluated in deterministic eval mode.

## H. DReSP Enhanced CAM 核验

The DPSL audit passed the elementwise enhanced identity, residual-off native recovery, and final-classifier replay. A fresh checkpoint replay with test-label permutation left the model feature and prediction path unchanged. The C5 coordinate rows were generated from feature arrays and unlabeled geometry only. True labels were read after coordinate generation for coloring and evaluation.

## I. C5 无监督结果

C5 used StandardScaler, PCA from 240 to 50 dimensions, and t-SNE with `n_components=2`, `perplexity=100`, `early_exaggeration=48`, `learning_rate=200`, `metric=euclidean`, `init=pca`, `random_state=0`, and 3,000 iterations. No NC, MCI, or AD labels entered coordinate generation. The table reports ten-fold mean ± population SD.

| 指标 | SPromptGL C5 | DReSP C5 |
|---|---:|---:|
| Raw240 silhouette | 0.522709 ± 0.123663 | 0.308585 ± 0.115618 |
| Standardized240 silhouette | 0.507685 ± 0.128617 | 0.167106 ± 0.062445 |
| PCA50 silhouette | 0.507859 ± 0.128543 | 0.170321 ± 0.060671 |
| 2D silhouette | 0.465973 ± 0.073851 | 0.430051 ± 0.131530 |
| NC within | 4.360107 ± 0.639993 | 4.617962 ± 1.609715 |
| MCI within | 6.626606 ± 0.718420 | 5.542213 ± 0.820184 |
| AD within | 1.153729 ± 0.279274 | 2.368727 ± 1.074624 |
| Macro within | 4.046814 ± 0.420970 | 4.176301 ± 1.042176 |
| Normalized within | 0.370434 ± 0.035892 | 0.492548 ± 0.120305 |
| NC-MCI distance | 15.469839 ± 0.967702 | 10.061428 ± 4.609939 |
| NC-AD distance | 27.668246 ± 1.085373 | 14.934947 ± 4.038660 |
| MCI-AD distance | 12.245197 ± 0.855019 | 10.083481 ± 1.933193 |
| Macro between | 18.461094 ± 0.730897 | 11.693285 ± 2.363094 |
| Between/within | 4.605061 ± 0.442401 | 2.969279 ± 0.814883 |
| Trustworthiness@15 | 0.994815 ± 0.004974 | 0.948318 ± 0.024356 |
| Trustworthiness@30 | 0.995259 ± 0.005137 | 0.942661 ± 0.024875 |
| Neighborhood overlap@15 | 0.787514 ± 0.085401 | 0.494894 ± 0.105539 |
| Neighborhood overlap@30 | 0.860513 ± 0.074869 | 0.572832 ± 0.097202 |
| Original-space KL | 0.122890 ± 0.050987 | 0.475876 ± 0.147156 |
| t-SNE KL | 0.117484 ± 0.052049 | 0.478672 ± 0.146634 |

SPromptGL has higher raw, standardized, PCA50, and C5 2D silhouette in this run. SPromptGL also has higher pairwise class-center distances, Between/within ratio, trustworthiness, neighborhood overlap, and original-space neighborhood agreement. DReSP C5 2D silhouette is `0.430051 ± 0.131530` compared with SPromptGL `0.465973 ± 0.073851`.

## J. Method A

Method A applies the post-hoc transform

```text
z_prime = mu_class + alpha * (z - mu_class) + beta * (mu_class - mu_global)
```

The ten formal settings are P0 `(1.00, 0.00)`, P1 `(0.85, 0.00)`, P2 `(0.65, 0.00)`, P3 `(0.45, 0.00)`, P4 `(1.00, 0.50)`, P5 `(1.00, 1.00)`, P6 `(0.85, 0.50)`, P7 `(0.65, 0.50)`, P8 `(0.45, 1.00)`, and P9 `(0.25, 2.00)`. P0 is elementwise identical to C5. Method A does not refit t-SNE, so its t-SNE KL value is recorded as `N/A`. Every Method A figure is marked `POST-HOC LABEL-GUIDED / EXPLORATORY`.

P7 raises the two-dimensional separation for both models. SPromptGL reaches `0.806576 ± 0.029513` and DReSP reaches `0.722449 ± 0.098254`. P9 raises separation further and reduces within-class distances, while trustworthiness remains below the C5 value. This is a label-guided geometric transformation and does not measure a new learned classifier.

## K. Method B

Method B first applies StandardScaler and PCA50, then computes patient distances. Same-class distances use `s * D`. Different-class distances use `D + gamma * m`, where `m` is the median nonzero original distance. The ten formal settings are S0 `(1.00, 0.00)`, S1 `(0.90, 0.00)`, S2 `(0.75, 0.00)`, S3 `(1.00, 0.25)`, S4 `(0.90, 0.25)`, S5 `(0.75, 0.25)`, S6 `(0.75, 0.50)`, S7 `(0.60, 0.50)`, S8 `(0.40, 1.00)`, and S9 `(1.00, 1.00)`. It uses precomputed metric, random initialization, and the same remaining t-SNE settings as C5. The same gamma is used for NC-MCI, NC-AD, and MCI-AD.

S0 is the closest label-aware baseline to C5 and keeps the original distance scale. S6 produces SPromptGL `0.660017 ± 0.031873` and DReSP `0.806393 ± 0.030308` for 2D silhouette. DReSP S6 has lower trustworthiness `0.944855 ± 0.017520` than DReSP C5. S9 produces DReSP `0.811216 ± 0.023299` with trustworthiness `0.944313 ± 0.018341`. These changes show that label-aware distance modification can increase visual separation while reducing agreement with the original PCA50 neighborhood.

The full ten-fold values for all 23 configurations are in `results/formal_summary.csv`. The complete same-fold paired records are in `results/paired_comparisons.csv`.

## L. N1 与 N2 负向对照

Both negative controls use one patient-level permutation with seed 2027. The permutation preserves class counts 209, 315, and 74 and is shared between models. Figures use true labels for color and geometry evaluation.

| 配置 | 模型 | 2D silhouette | Between/within | Trustworthiness@15 | NC-MCI | NC-AD | MCI-AD |
|---|---|---:|---:|---:|---:|---:|---:|
| AP7 | SPromptGL | 0.806576 ± 0.029513 | 10.627063 ± 1.020926 | 0.987916 ± 0.005533 | 23.204759 ± 1.451553 | 41.502369 ± 1.628059 | 18.367796 ± 1.282528 |
| AP7 | DReSP | 0.722449 ± 0.098254 | 6.852182 ± 1.880499 | 0.938263 ± 0.018596 | 15.092141 ± 6.914908 | 22.402421 ± 6.057990 | 15.125222 ± 2.899789 |
| AP9 | SPromptGL | 0.966771 ± 0.003521 | 55.260726 ± 5.308818 | 0.988859 ± 0.005309 | 46.409518 ± 2.903105 | 83.004739 ± 3.256119 | 36.735592 ± 2.565056 |
| AP9 | DReSP | 0.948238 ± 0.019091 | 35.631347 ± 9.778594 | 0.942241 ± 0.019607 | 30.184283 ± 13.829816 | 44.804842 ± 12.115980 | 30.250444 ± 5.799578 |
| BS0 | SPromptGL | 0.468088 ± 0.074630 | 4.594295 ± 0.449459 | 0.995104 ± 0.004798 | 15.523247 ± 1.172506 | 27.762738 ± 1.492294 | 12.316321 ± 0.865693 |
| BS0 | DReSP | 0.434441 ± 0.126255 | 3.022590 ± 0.786607 | 0.947822 ± 0.023875 | 10.137199 ± 4.576098 | 15.128799 ± 3.804150 | 9.903306 ± 1.871126 |
| BS6 | SPromptGL | 0.660017 ± 0.031873 | 8.280157 ± 0.979312 | 0.989473 ± 0.005196 | 29.837018 ± 5.504232 | 38.018072 ± 3.560221 | 12.109173 ± 0.787031 |
| BS6 | DReSP | 0.806393 ± 0.030308 | 12.380739 ± 2.641860 | 0.944855 ± 0.017520 | 42.767752 ± 6.145609 | 32.059771 ± 6.145119 | 13.599875 ± 1.196804 |
| BS9 | SPromptGL | 0.695127 ± 0.021898 | 10.215220 ± 1.151287 | 0.989010 ± 0.005639 | 37.792438 ± 5.261536 | 46.124753 ± 6.947679 | 12.541460 ± 0.685250 |
| BS9 | DReSP | 0.811216 ± 0.023299 | 12.135491 ± 2.542028 | 0.944313 ± 0.018341 | 41.863468 ± 6.747845 | 31.287538 ± 6.244695 | 13.885139 ± 1.259205 |
| AN1 | SPromptGL | 0.464476 ± 0.073179 | 4.582055 ± 0.432065 | 0.992185 ± 0.004884 | 10.060060 ± 0.631342 | 17.983627 ± 0.704584 | 7.954803 ± 0.555411 |
| AN1 | DReSP | 0.424980 ± 0.128682 | 2.910724 ± 0.794448 | 0.938392 ± 0.021130 | 6.554686 ± 3.022277 | 9.703572 ± 2.631623 | 6.585662 ± 1.285392 |
| BN2 | SPromptGL | 0.208929 ± 0.061470 | 1.594312 ± 0.210328 | 0.970577 ± 0.004970 | 6.805029 ± 0.854625 | 12.706714 ± 0.842826 | 5.971472 ± 1.275518 |
| BN2 | DReSP | 0.000714 ± 0.023886 | 0.265355 ± 0.061294 | 0.920086 ± 0.020639 | 2.670709 ± 1.205018 | 4.522845 ± 1.294405 | 3.602781 ± 1.195683 |

N1 uses Method A with shuffled labels at alpha 0.65 and beta 0.50. N2 uses Method B with shuffled labels at s 0.75 and gamma 0.50. The drop from the labeled formal configurations and the lower true-label separation show that external labels can manipulate the displayed geometry. The negative controls do not support a learned disease representation claim.

## M. Fold 7 与 Fold 8 参数扫描

Method A scanned the 25 alpha and beta combinations from the locked lists `[1.00, 0.85, 0.65, 0.45, 0.25]` and `[0, 0.25, 0.50, 1.00, 2.00]`. Method B scanned the 25 combinations from `[1.00, 0.90, 0.75, 0.60, 0.40]` and `[0, 0.10, 0.25, 0.50, 1.00]`. Folds 7 and 8 produced 200 scan records. Repeated formal Method B settings reused the cached coordinate computations.

## N. 三分类几何指标

The implementation computes Raw240, Standardized240, PCA50, and 2D silhouette, NC, MCI, and AD within distances, Macro and Weighted within distances, Normalized within distance, all three class-pair distances, Macro between distance, Between/within ratio, Trustworthiness at 15 and 30, Neighborhood Overlap at 15 and 30, t-SNE KL divergence, and original-space KL divergence. Macro values weight NC, MCI, and AD equally. Trustworthiness uses the unmodified PCA50 reference for every method.

The C5 table above gives the complete two-model core comparison. For direct same-fold DReSP minus SPromptGL comparisons, the following values are mean ± population SD.

| 同折配置 | Δ2D silhouette | ΔTrustworthiness@15 | ΔTrustworthiness@30 | ΔBetween/within | ΔNC-MCI | ΔNC-AD | ΔMCI-AD |
|---|---:|---:|---:|---:|---:|---:|---:|
| C5 | -0.035922 ± 0.179680 | -0.046497 ± 0.023130 | -0.052598 ± 0.023914 | -1.635782 ± 1.044062 | -5.408412 ± 5.184597 | -12.733299 ± 4.285427 | -2.161716 ± 2.070536 |
| A P7 | -0.084127 ± 0.112666 | -0.049653 ± 0.018626 | -0.054649 ± 0.020648 | -3.774881 ± 2.409375 | -8.112617 ± 7.776895 | -19.099948 ± 6.428141 | -3.242574 ± 3.105804 |
| A P9 | -0.018533 ± 0.020796 | -0.046619 ± 0.018713 | -0.051599 ± 0.019067 | -19.629379 ± 12.528750 | -16.225235 ± 15.553791 | -38.199897 ± 12.856282 | -6.485148 ± 6.211608 |
| B S0 | -0.033647 ± 0.176969 | -0.047282 ± 0.022885 | -0.053830 ± 0.023146 | -1.571705 ± 1.028451 | -5.386048 ± 5.209665 | -12.633939 ± 4.204995 | -2.413015 ± 1.930256 |
| B S6 | 0.146376 ± 0.042826 | -0.044619 ± 0.016381 | -0.046202 ± 0.014415 | 4.100582 ± 2.657741 | 12.930734 ± 7.998466 | -5.958301 ± 6.301685 | 1.490702 ± 1.383406 |
| B S9 | 0.116089 ± 0.030283 | -0.044697 ± 0.017422 | -0.046694 ± 0.015445 | 1.920271 ± 2.164334 | 4.071030 ± 6.393419 | -14.837215 ± 5.490117 | 1.343679 ± 1.379256 |
| N1 | -0.039496 ± 0.175059 | -0.053793 ± 0.020604 | -0.058011 ± 0.021435 | -1.671331 ± 1.006830 | -3.505374 ± 3.396166 | -8.280054 ± 2.787991 | -1.369141 ± 1.374286 |
| N2 | -0.208215 ± 0.079709 | -0.050491 ± 0.020455 | -0.059406 ± 0.018358 | -1.328957 ± 0.211691 | -4.134320 ± 1.353141 | -8.183869 ± 1.615392 | -2.368692 ± 1.410090 |

The unmodified DReSP enhanced representation has lower raw and standardized high-dimensional separation in these paired comparisons. Its C5 class-center distances and neighborhood retention are also lower. Method B S6 and S9 can reverse the 2D silhouette delta through explicit label-aware distance changes, while the trustworthiness delta stays negative.

## O. 两模型十折配对统计

The direct paired rows use the same fold, patient order, true labels, and metric implementation for both models. The C5 2D silhouette delta is `-0.035922 ± 0.179680`, the Trustworthiness@15 delta is `-0.046497 ± 0.023130`, the NC-MCI distance delta is `-5.408412 ± 5.184597`, the NC-AD distance delta is `-12.733299 ± 4.285427`, and the MCI-AD distance delta is `-2.161716 ± 2.070536`.

## P. Silhouette interpretation

DReSP does not exceed SPromptGL on Raw240, Standardized240, PCA50, or C5 2D silhouette. Method A increases 2D silhouette after labels are inserted into the post-hoc transform. Method B can produce larger DReSP 2D silhouette at S6 and S9 because its distance matrix directly uses class labels. These values describe the specified visualization transformations.

## Q. Trustworthiness interpretation

SPromptGL C5 Trustworthiness@15 is `0.994815 ± 0.004974` and DReSP C5 is `0.948318 ± 0.024356`. At 30 neighbors the corresponding values are `0.995259 ± 0.005137` and `0.942661 ± 0.024875`. The DReSP C5 reduction is accompanied by lower neighborhood overlap at both 15 and 30 neighbors. The label-aware configurations can increase two-dimensional class separation while retaining less of the original PCA50 neighborhood.

## R. 550 张 PNG 审计

The Formal directory contains 230 PNG files, one row with SPromptGL and DReSP and one of 23 configurations for each fold. The Paired directory contains 220 PNG files in a two by two layout. The Scan directory contains 100 PNG files in a one by two layout. Formal and Paired files are 600 DPI. Scan files are 300 DPI. Representative dimensions are 7200 by 3300, 6000 by 5400, and 3600 by 1650 pixels.

Every figure has white background, the fixed colors NC `#4C9A91`, MCI `#E6B15C`, and AD `#D98282`, 598 plotted patients, consistent point size and alpha, and the required label participation text. The figure audit found no missing configuration, title mismatch, dimension mismatch, or count mismatch.

## S. 原始模型与 checkpoint 不变性

The model implementation and historical checkpoint SHA256 values in the source manifest were unchanged during the experiment. The new code is confined to this experiment directory. No checkpoint was copied into the output as a model artifact, and no historical split or training member was edited.

## T. 必要结果文件

The key files are

- `config.json`
- `source_manifest.json`
- `code/extract_features.py`
- `code/run_tsne.py`
- `code/audit.py`
- `inputs/features/` with 20 verified feature sets
- `results/coordinates/` with cached coordinates and metadata
- `results/formal_metrics.csv`
- `results/formal_summary.csv`
- `results/scan_metrics.csv`
- `results/paired_comparisons.csv`
- `results/figures/formal/`
- `results/figures/paired/`
- `results/figures/scan/`
- `audits/final_audit.json`
- `final_audit.json`
- `results/final_report.md`
- `README.md`

The two audit JSON paths are identical audit outputs retained at the requested root and audit locations.

## U. 最终科研结论

1. The true DReSP Enhanced CAM240 representation has lower Raw240, standardized240, and PCA50 class separation than the true SPromptGL CAM240 representation in this experiment. Its C5 two-dimensional separation is also lower on average.
2. C5 does not show DReSP outperforming SPromptGL on silhouette, class-center distances, trustworthiness, or neighborhood overlap.
3. NC-MCI, NC-AD, and MCI-AD distances are all lower for DReSP C5 on average. The largest paired decrease is NC-AD.
4. DReSP has lower trustworthiness and neighborhood overlap in C5. Method B S6 and S9 can improve its displayed 2D silhouette after explicit label-aware distance modification, while trustworthiness remains lower.
5. Method A and Method B changes include true labels by construction. P0 is a coordinate identity check, while the other settings are exploratory visual transforms. Their separation cannot be interpreted as a new classifier result.
6. N1 and N2 preserve class counts and use the same patient permutation for both models. Their geometry confirms that external labels can alter apparent class structure.
7. The 17 historical training-test overlaps and the cumulative E83.9.2-G2 protocol limit generalization claims. This report therefore describes representation and visualization behavior under the historical protocol and does not present an independent uncontaminated estimate.

No new ACC or AUC training result was created. The historical ACC and AUC values were used only for checkpoint identity and replay verification.

## 恢复命令

```bash
cd /model/spromptgl/experiment/experiment_dresp_tadpole_two_model_tsne
python code/extract_features.py
python code/run_tsne.py
python code/audit.py
```

The extraction and t-SNE scripts reuse verified caches and skip completed fold and configuration outputs. The final status is written in `config.json` after the closing audit.
