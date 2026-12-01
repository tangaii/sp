# DReSP TADPOLE Two-Model t-SNE Visualization

Status `COMPLETE_AUDITED`.

Authoritative root

`/model/spromptgl/experiment/experiment_dresp_tadpole_two_model_tsne`

The former `/data/adodas/SPromptGL-main/experiment/experiment_dresp_tadpole_two_model_tsne` mount produced OSSFS errno 5 during a write probe. Its completed files were copied to the `/model` root and verified byte for byte. Only the `/model` root is authoritative.

The experiment compares complete E83.4-G1 SPromptGL and complete E83.9.2-G2 DReSP. It uses the locked 598-patient TADPOLE data, the original ten-fold split, 20 verified CAM240 feature sets, C5, Method A, Method B, N1, N2, and Fold 7 and Fold 8 scans. Historical overlap is disclosed as `TRAIN_TEST_OVERLAP_CONTAMINATED`.

Key outputs

- 460 formal metric rows
- 200 scan metric rows
- 230 Formal PNG files at 600 DPI
- 220 Paired PNG files at 600 DPI
- 100 Scan PNG files at 300 DPI
- 127 audit checks, all `PASS`

Run the resumable commands from this directory

```bash
python code/extract_features.py
python code/run_tsne.py
python code/audit.py
```

The complete report is in `results/final_report.md`. The source and checkpoint manifest is in `source_manifest.json`. The final audit is in `audits/final_audit.json` and `final_audit.json`.
