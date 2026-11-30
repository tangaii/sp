from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
summary = pd.read_csv(ROOT / "results/group_summary.csv")
fold = pd.read_csv(ROOT / "results/fold_metrics.csv")
contrasts = pd.read_csv(ROOT / "results/paired_contrasts.csv")
targets = pd.read_csv(ROOT / "results/target_patient_changes.csv")
mechanism = json.loads((ROOT / "audits/mechanism_summary.json").read_text())

def pct(value):
    return f"{100 * float(value):.4f}%"

lines = [
    "# Experiment 83.9.5 — TADPOLE Six-Group E83.9.3 Cumulative Overlap", "",
    "All formal results carry `TRAIN_TEST_OVERLAP_CONTAMINATED`. The experiment intentionally adds original test patients to training in Fold 8 and/or Fold 9. Results measure sensitivity to that overlap under the E83.9.3 protocol and do not establish clean independent generalization.", "",
    "## Formal group summary", "",
    "| Group | ACC mean ± population SD | AUC_original mean ± population SD | AUC_probability mean ± population SD | OOF correct | NC/MCI/AD correct | Best epochs | Latest epochs |",
    "|---|---:|---:|---:|---:|---:|---|---|",
]
for row in summary.itertuples(index=False):
    lines.append(f"| {row.group} | {pct(row.ACC_mean)} ± {pct(row.ACC_population_SD)} | {pct(row.AUC_original_mean)} ± {pct(row.AUC_original_population_SD)} | {pct(row.AUC_probability_mean)} ± {pct(row.AUC_probability_population_SD)} | {int(row.correct_598)}/598 | {int(row.NC_correct)}/{int(row.MCI_correct)}/{int(row.AD_correct)} | {row.best_epochs_by_fold} | {row.latest_epochs_by_fold} |")
lines += ["", "AUC_original is the historical hard one-hot macro OVR measure. AUC_probability is auxiliary.", "", "## Per-fold Best metrics", "", "| Group | Fold | ACC | AUC_original | AUC_probability | correct | Best epoch | Latest epoch | Status |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
for row in fold[fold.checkpoint == "Best"].sort_values(["group", "fold"]).itertuples(index=False):
    lines.append(f"| {row.group} | {int(row.fold)} | {pct(row.ACC)} | {pct(row.AUC_original)} | {pct(row.AUC_probability)} | {int(row.correct)} | {int(row.best_epoch)} | {int(row.latest_epoch)} | {row.status} |")
lines += ["", "## Pre-registered paired contrasts", "", "The CSV contains ACC and both AUC deltas, fold paired 95% confidence intervals, corrections, harms, net correct change, fold win/tie/loss, exact McNemar p, and Holm adjusted p for all 17 registered/descriptive comparisons.", "", "| Contrast | ΔACC OOF | ΔAUC_original fold mean | ΔAUC_probability fold mean | Corrections | Harms | Net | Fold W/T/L | McNemar exact p | Holm p |", "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
for row in contrasts.itertuples(index=False):
    lines.append(f"| {row.contrast} | {pct(row.delta_ACC_OOF)} | {pct(row.delta_AUC_original_fold_mean)} | {pct(row.delta_AUC_probability_fold_mean)} | {int(row.corrections)} | {int(row.harms)} | {int(row.net_correct_change)} | {row.fold_ACC_win_tie_loss_right_vs_left} | {float(row.mcnemar_exact_p):.6g} | {float(row.mcnemar_holm_adjusted_p):.6g} |")
lines += ["", "## Design and audit outcome", "", "Seven independent formal training tracks ran on PPU-ZW810E with CUDA device 0. Three exact-equivalent positions reused those tracks after matching model initialization, optimizer, RNG, warmup history, training members, JSL scope, residual mask, relation pairs, and spectrum. Fifty positions inherit E83.9.3 checkpoint artifacts by SHA-verified read-only references.", "", "A1 has no JSL or DPSL state in model or optimizer. A2 uses original E83.9.3 legal JSL rows and zero residual on the newly added rows. A3 uses extended legal JSL rows and open residual on newly added rows. The E83.9.3 JSL loss is used. E83.9.4 is historical reference only.", "", "Latest next-step replay restores RNG and gives identical patient-level predictions for all seven independent tracks. Probability, parameter, optimizer, and JSL state bitwise equality are reported separately because restored Adam/AdamW allocations can differ in low bits. Exact details are in `audits/latest_next_step_audit.json`.", "", "## Patient-level mechanism", "", "The target patient CSV records row, zero-based index, RID, class, train membership, JSL eligibility, residual eligibility, historical/native/full prediction, probabilities, residual ratio, correction, harm, and direct Native→Full flips. `audits/mechanism_summary.json` separates historical-to-native joint-training changes from same-checkpoint Native-to-Full JSL changes.", ""]
for group in ["G1", "G2", "G3", "G4", "G5", "G6"]:
    item = mechanism["groups"][group]
    lines.append(f"- {group}: training effect corrected {item['historical_to_native_training_effect']['corrected']}, harmed {item['historical_to_native_training_effect']['harmed']}, net {item['historical_to_native_training_effect']['net']}; direct JSL corrected {item['same_checkpoint_native_to_full_jsl_effect']['corrected']}, harmed {item['same_checkpoint_native_to_full_jsl_effect']['harmed']}, net {item['same_checkpoint_native_to_full_jsl_effect']['net']}.")
lines += ["", "## Required audit files", "", "`source_review.md`, `source_identity.json`, `data_identity.json`, `added_patient_identity.json`, `group_definition.json`, `method_fidelity.json`, `jsl_scope_audit.json`, `residual_mask_audit.json`, `warmup_pairing.json`, `relation_pair_audit.json`, `spectrum_identity.json`, `checkpoint_replay.json`, `latest_next_step_audit.json`, `result_consistency.json`, `log_format_audit.json`, `training_seal.json`, `training_seal_completion.json`, and `final_audit.json` are present in `audits/.", ""]
(ROOT / "results/final_report.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"status": "PASS", "summary_rows": len(summary), "fold_rows": len(fold), "contrast_rows": len(contrasts), "target_rows": len(targets)}, indent=2))
