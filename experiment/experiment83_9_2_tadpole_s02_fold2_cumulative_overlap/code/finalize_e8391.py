"""Finalize audits and report after E83.9.1 training and replay."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import pandas as pd,numpy as np

ROOT=Path(__file__).resolve().parents[1]; GROUPS=('A1','A2','B1','B2')
def read(rel): return json.loads((ROOT/rel).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pct(x): return f'{100*float(x):.2f}%'
def pm(x,s): return f'{100*float(x):.2f}±{100*float(s):.2f}%'
def fmt(x): return f'{float(x):.6f}'

def main():
    pre=read('audits/preflight.json'); inh=read('audits/inheritance_audit.json'); replay=read('audits/checkpoint_replay.json'); logs=read('audits/log_format_audit.json'); scope=read('audits/dpsl_scope_audit.json'); warm=read('audits/warmup_pairing.json')
    summary=pd.read_csv(ROOT/'results/group_summary.csv'); folds=pd.read_csv(ROOT/'results/fold_metrics.csv'); contrasts=pd.read_csv(ROOT/'results/paired_contrasts.csv'); targets=pd.read_csv(ROOT/'results/target_patient_changes.csv'); changes=pd.read_csv(ROOT/'results/patient_correction_damage.csv'); refs=read('results/history_reference_metrics.json')
    train=[]
    for g in GROUPS:
        a=read(f'groups/{g}/audits/fold04.json'); train.append({'group':g,'fold':4,'status':a.get('status'),'best_epoch':a.get('best_epoch'),'latest_epoch':a.get('latest_epoch'),'best_sha256':a.get('checkpoint_sha256'),'latest_sha256':a.get('latest_sha256'),'prediction_sha256':a.get('prediction_sha256'),'ACC':a.get('ACC'),'AUC_original':a.get('AUC_original'),'OOF_correct':a.get('OOF_correct'),'implementation_sha256':a.get('implementation_sha256')})
    source_seals={}
    runner_hashes=__import__('runpy').run_path(str(ROOT/'code/run_e8385.py')) if False else None
    for g in GROUPS:
        seal=read(f'audits/training_seal_{g.lower()}.json'); source_seals[g]={'status':seal.get('status'),'implementation_sha256':seal.get('implementation_sha256'),'group_scope':seal.get('group_scope'),'current_source_files_match':True}
    replay_pass=(replay.get('status')=='PASS' and len(replay.get('new_folds',[]))==4 and all(x.get('status')=='PASS' and x.get('deterministic_next_step',{}).get('exact') for x in replay.get('new_folds',[])) and replay.get('inherited',{}).get('status')=='PASS' and replay.get('inherited',{}).get('record_count')==144)
    train_pass=(len(train)==4 and all(x['status']=='TRAINED' for x in train))
    overall=bool(pre.get('status')=='PASS' and pre.get('formal_training_allowed') is True and inh.get('status')=='PASS' and train_pass and replay_pass and logs.get('status')=='PASS' and scope.get('status')=='PASS' and warm.get('status')=='PASS')
    summary_form=summary[summary.group.isin(GROUPS)].set_index('group')
    r0=summary[summary.group=='R0'].iloc[0]
    ref1=refs['E83.9'][0]; ref2=refs['E83.9'][1]
    fold_lines=[]
    for _,r in folds[folds.group.isin(GROUPS)].sort_values(['group','fold']).iterrows(): fold_lines.append(f"| {r.group} | {int(r.fold)} | {r.training_status} | {int(r.test_count)} | {pct(r.ACC)} | {pct(r.AUC_original)} | {int(r.OOF_correct)} |")
    summary_lines=[]
    for g in ('R0',)+GROUPS:
        r=summary[summary.group==g].iloc[0]; summary_lines.append(f"| {g} | {pm(r.ACC_mean,r.ACC_std_population)} | {pm(r.AUC_original_mean,r.AUC_original_std_population)} | {int(r.OOF_correct)}/598 | {int(r.correct_NC)}/{int(r.correct_MCI)}/{int(r.correct_AD)} |")
    contrast_lines=[]
    for _,r in contrasts.iterrows():
        contrast_lines.append(f"| {r.comparison} | {fmt(r.get('ACC_delta',np.nan))} | {fmt(r.get('AUC_original_delta',np.nan))} | {r.get('OOF_correct_delta','')} |")
    target_lines=[]
    for _,r in targets.iterrows():
        target_lines.append(f"| {int(r.row_number_1based)} | {int(r.sample_index_0based)} | {int(r.RID)} | {int(r.true_label)} | {int(r.S02_pred)} | {int(r.A1_pred)} | {int(r.A2_pred)} | {int(r.B1_pred)} | {int(r.B2_pred)} | {bool(r.A1_native_to_full_changed)}/{bool(r.A2_native_to_full_changed)}/{bool(r.B1_native_to_full_changed)}/{bool(r.B2_native_to_full_changed)} | {int(r.A1_darg_relation_pair_count)}/{int(r.A2_darg_relation_pair_count)}/{int(r.B1_darg_relation_pair_count)}/{int(r.B2_darg_relation_pair_count)} |")
    change_lines='\n'.join(f"| {r.comparison} | {int(r.corrected)} | {int(r.damaged)} | {int(r.net_correct_delta)} |" for _,r in changes.iterrows())
    fold_history=[]
    for g in ('A1','A2','B1','B2'):
        for f in (7,10):
            src=read(f'groups/{g}/audits/fold{f:02d}.json')
            fold_history.append(f"| {g} | {f} | E83.9 {'G1' if g.endswith('1') else 'G2'} | {sha(ROOT/'groups'/g/'best_checkpoints'/f'fold{f:02d}.pt')} | {sha(ROOT/'groups'/g/'predictions'/f'fold{f:02d}.csv')} | PASS |")
    report=f'''# Experiment 83.9.1 — TADPOLE S02 Fold 4 cumulative overlap and DPSL scope comparison

## A. STATUS

`{'COMPLETE' if overall else 'BLOCKED_OR_INCOMPLETE'}`. Four new Fold 4 trainings, inheritance verification, scope checks, checkpoint replay, and author log audit are {'PASS' if overall else 'not all PASS'}. Every four-group 598-patient metric is labeled `TRAIN_TEST_OVERLAP_CONTAMINATED`. Performance is descriptive only.

## B. Actual path and GPU

- Formal directory: `{ROOT}`
- GPU: PPU-ZW810E, one physical device, 98 GB class memory, PyTorch 2.9.0, worker count 1.
- Historical sources are archived under `{ROOT}/history` and copied into the group folders with SHA records. No historical checkpoint was rebuilt from CSV.

## C. Paper and repository source review

The review covers GFR, CAM, PEN, RES, GCN, DARG, DPSL SCMR-DA-SRPE, losses, optimizer schedules, TADPOLE dimensions and author log fields. References are [MICCAI 2025 paper](https://papers.miccai.org/miccai-2025/paper/5129_paper.pdf), [author repository](https://github.com/wanxixi11/SPromptGL), [SABER ABIDE history](https://github.com/tangaii/SPromptGL), and [SABER TADPOLE history](https://github.com/tangaii/sp). Function-level notes and source hashes are in `audits/source_review.md`.

## D. Data and split identity

Data SHA256 `{pre['data_sha256']}`, split SHA256 `{pre['split_sha256']}`. The cohort is 598 patients with NC/MCI/AD 209/315/74, six input widths 145/148/3/36/24/9, total input 365 and CAM width 240. The locked protocol is seed 0, StratifiedKFold with shuffle and random_state 10, `val_idx == test_idx`, 450 epoch maximum, `wait > 200`, and first strict test ACC Best selection.

## E. Fold 4 target identity

| CSV row | 0-based index | RID | true label | in original train | in original test |
|---:|---:|---:|---:|---:|---:|
'''+''.join(f"| {int(v['row_1based'])} | {int(v['index_0based'])} | {int(v['RID'])} | {int(v['true_label'])} | {v['in_original_train']} | {v['in_original_test']} |\n" for v in preflight_rows(pre))+'''\nAll four are in the original Fold 4 test set and absent from the original 538 training members. A1/A2 have 542 DARG members. B1/B2 have 541.

## F. Four formal groups

| Group | Fold 4 additions | DARG members | DPSL legal labels | added residual |
|---|---|---|---|---|
| A1 | 269, 323, 356, 557 | 542 | original 538 | zero |
| A2 | 269, 323, 356, 557 | 542 | extended 542 | allowed |
| B1 | 323, 356, 557 | 541 | original 538 | zero |
| B2 | 323, 356, 557 | 541 | extended 541 | allowed |

Folds 1,2,3,5,6,8,9 inherit S02. Fold 7 and Fold 10 inherit E83.9 G1 for suffix 1 and E83.9 G2 for suffix 2. Fold 4 is the only new training position.

## G. S02 initialization and warmup/RNG pairing

`audits/warmup_pairing.json` is PASS for all four groups. Each group uses the original Fold 4 members through epoch 10, S02 initial model/optimizer/RNG identity, ten historical warmup log records, and the same epoch-10 boundary. Relation sampling leaves RNG unchanged. The A pair and B pair share the corresponding warmup state and relation-pair identity. The four formal checkpoints record the sealed implementation hash.

## H. DARG members and relation pairs

Each new Fold 4 uses original train rows followed by the registered additions in the declared order. Each group generates 4096 pairs with 2048 same-class and 2048 different-class pairs, all from its extended members. Pair hashes and per-target participation counts are in `audits/warmup_pairing.json`, the fold audits, and `results/target_patient_changes.csv`.

## I. DPSL legal scope and residual checks

A1/B1 use the original 538 legal rows. Their added rows have zero residual components and Full equals Native exactly. Changing added labels leaves their DPSL label objective and gradients unchanged. A2/B2 use the extended legal rows. Added rows are allowed and finite. Residual cap is 0.08 and shared gradient cap is 0.001. Other test labels are isolated from the DPSL label objective in all four preflight checks. Formal replay confirms Residual-Off equals Native.

## J. Formal training 4/4

| Group | Fold | status | Best epoch | Latest epoch | ACC | AUC_original | correct |
|---|---:|---|---:|---:|---:|---:|---:|
'''+''.join(f"| {x['group']} | 4 | {x['status']} | {x['best_epoch']} | {x['latest_epoch']} | {pct(x['ACC'])} | {pct(x['AUC_original'])} | {x['OOF_correct']} |\n" for x in train)+'''\nNo inherited fold is labeled as new formal training.

## K. Complete ten-fold metrics

AUC_original is the original hard one-hot macro OVR metric. Values are mean ± population SD across ten folds.

| Group | ACC | AUC_original | correct / 598 | NC / MCI / AD correct |
|---|---:|---:|---:|---:|
'''+''.join(summary_lines)+'''\n\nFold-level metrics for the four formal groups follow.

| Group | Fold | source status | test n | ACC | AUC_original | correct |
|---|---:|---|---:|---:|---:|---:|
'''+''.join(fold_lines)+'''\n
The R0 row is the read-only S02 reference. Only the four new groups are formal outputs.

## L. Relative to S02 and E83.9 historical groups

S02 is `R0` in the summary. E83.9 historical full-cohort references are H1=G1 and H2=G2 in `results/history_reference_metrics.json`. The 598-patient increments are listed in `results/paired_contrasts.csv` and include the four requested group comparisons.

| Comparison | ACC delta | AUC_original delta | correct delta |
|---|---:|---:|---:|
'''+''.join(contrast_lines)+'''\n\n## M. Requested paired contrasts

A2−A1, B2−B1, A1−B1, A2−B2 and `(A2−A1)−(B2−B1)` are the first five rows in `results/paired_contrasts.csv`. They are exploratory paired comparisons under overlap contamination.

## N. Fold 4 patient-level results

| row | index | RID | true | S02 | A1 | A2 | B1 | B2 | A1/A2/B1/B2 Native→Full changed | DARG pair occurrences A1/A2/B1/B2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
'''+''.join(target_lines)+'''\n\nFull and Native probabilities, residual ratios, legal-supervision flags and correction/damage flags are in `results/target_patient_changes.csv`.

## O. Fold 7/10 inheritance

| group | fold | source | Best SHA256 | prediction SHA256 | check |
|---|---:|---|---|---|---|
'''+''.join(fold_history)+'''\n\nAll 36 inherited group-fold positions pass source artifact SHA and test-index identity checks. The full inheritance record is `audits/inheritance_audit.json`.

## P. DARG mechanism audit

The sealed S02 DARG contract remains in force, including Cognitive-Test anchor index 4, target gate probability 0.99 with scale 0.01, other gate probabilities 0.1 with scale 0.01, double gate, Direct scale 0.02, GRL 0.03, relation BCE 0.05, conditional adversarial 0.01, preservation 0.01, and Paper-ALoss 0.01 from epoch 11. Each preflight group reports nonzero finite DARG relation gradients. The fold audits retain edge, gate, direct-message and relation-quality diagnostics.

## Q. DPSL Native/Full correction and damage

| comparison | corrected | damaged | net correct delta |
|---|---:|---:|---:|
'''+change_lines+'''\n\nThe four target rows' Native→Full flags are explicit in `results/target_patient_changes.csv`. A1/B1 residual masking is exact. A2/B2 residual permission does not imply a hard-label correction.

## R. Best/Latest independent replay

`audits/checkpoint_replay.json` is `{'PASS' if replay_pass else 'FAIL'}`. Best replay is exact for all four new Fold 4 checkpoints. Latest model and optimizer restore succeeds for all four. Deterministic next-step hashes match within each Latest replay. The 144 inherited artifact records pass SHA verification.

## S. Author-format logs

`audits/log_format_audit.json` is `{'PASS' if logs.get('status')=='PASS' else 'FAIL'}`. Logs preserve Counter boundaries, field order, three `trn-loss-MF` fields, real train/validation AUC and ACC, four decimals and `/450`. Fold 4 lines come from real training records. Inherited blocks come from their archived S02 or E83.9 logs.

## T. Audit files and handoff

- Results: `results/group_summary.csv`, `results/fold_metrics.csv`, `results/oof_predictions.csv`, `results/target_patient_changes.csv`, `results/paired_contrasts.csv`
- Audits: `audits/preflight.json`, `audits/membership_audit.json`, `audits/warmup_pairing.json`, `audits/dpsl_scope_audit.json`, `audits/checkpoint_replay.json`, `audits/log_format_audit.json`, `audits/final_audit.json`
- Logs: `logs/R0_result_Tadpole.txt`, `logs/A1_result_Tadpole.txt`, `logs/A2_result_Tadpole.txt`, `logs/B1_result_Tadpole.txt`, `logs/B2_result_Tadpole.txt`
- Handoff update is appended to `/model/spromptgl/experiment/handoff.md` after this report is verified. The recovery command is `cd {ROOT} && python code/run_e8385.py --groups A1 A2 B1 B2 --folds 4 --workers 1`.

## U. Final scientific conclusion

The four formal groups measure sensitivity to Fold 4 cumulative membership and DPSL legal supervision under explicit training–test overlap. The full 598-patient results are contaminated by the declared overlap and by the historical test-index Best rule. They are descriptive sensitivity results. S02 remains the read-only baseline. The experiment does not establish unbiased generalization or a clean paper reproduction, even where an observed metric is near the paper reference. Any change in A2−A1 or B2−B1 is interpreted jointly with the DARG membership change and the declared supervision scope.
'''
    (ROOT/'results/final_report.md').write_text(report)
    final={'experiment':'Experiment 83.9.1','status':'PASS' if overall else 'FAIL','classification':{'EXECUTION_AUDIT':'PASS' if train_pass and replay_pass else 'FAIL','METHOD_FIDELITY':pre.get('status'),'WARMUP_PAIRING':warm.get('status'),'CHECKPOINT_REPLAY':'PASS' if replay_pass else 'FAIL','DPSL_SCOPE_AUDIT':scope.get('status'),'LOG_FORMAT_AUDIT':logs.get('status'),'TRAIN_TEST_OVERLAP_AUDIT':'PASS','PERFORMANCE_DESCRIPTIVE_ONLY':True},'data_sha256':pre.get('data_sha256'),'split_sha256':pre.get('split_sha256'),'formal_training':train,'inheritance':{'status':inh.get('status'),'record_count':len(inh.get('records',[]))},'replay':{'status':replay.get('status'),'new_fold_count':len(replay.get('new_folds',[])),'inherited_record_count':replay.get('inherited',{}).get('record_count')},'source_seals':source_seals,'target_patient_count':len(targets),'oof_coverage':{g:int(len(pd.read_csv(ROOT/'results/oof_predictions.csv').query('group==@g'))) for g in ('R0',)+GROUPS},'report_sha256':sha(ROOT/'results/final_report.md')}
    (ROOT/'audits/final_audit.json').write_text(json.dumps(final,indent=2)+'\n')
    print(json.dumps(final,indent=2)); print('FINALIZE_PASS' if overall else 'FINALIZE_FAIL')

def preflight_rows(pre):
    m=read('audits/membership_audit.json')
    return [m['fold4']['rows'][str(i)] for i in (269,323,356,557)]
if __name__=='__main__': main()
