"""Inherit and independently verify the 36 E83.9.1 group-fold positions."""
from __future__ import annotations
import hashlib, json, os, shutil
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E8391 = Path('/data/adodas/SPromptGL-main/experiment/experiment83_9_1_tadpole_s02_four_group_cumulative_overlap')
INHERITED = (1,3,4,5,6,7,8,9,10)
GROUPS = ('G1','G2','G3','G4')
SOURCE_GROUP = {'G1':'A1','G2':'A2','G3':'B1','G4':'B2'}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def link_or_copy(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if sha(dst) != sha(src): raise RuntimeError(f'existing inherited target differs {dst}')
        return 'existing'
    try:
        if os.stat(src).st_dev == os.stat(dst.parent).st_dev:
            os.link(src, dst)
            mode = 'hardlink'
        else:
            os.symlink(src, dst)
            mode = 'symlink'
    except OSError:
        shutil.copy2(src, dst)
        mode = 'copy'
    if sha(dst) != sha(src): raise RuntimeError(f'linked artifact differs {dst}')
    return mode

def main():
    splits = json.loads((ROOT/'inputs/split_indices.json').read_text())['splits']
    split_map = {int(x['fold']): np.asarray(x['test_idx'], dtype=np.int64) for x in splits}
    records = []
    folds = {}
    for group in GROUPS:
        source_group = SOURCE_GROUP[group]
        checks = []
        for fold in INHERITED:
            fold_check = {'fold': fold, 'source_group': source_group, 'artifacts': []}
            for kind, suffix in [('best_checkpoints','.pt'), ('latest_checkpoints','.pt'), ('predictions','.csv'), ('audits','.json')]:
                src = E8391/'groups'/source_group/kind/f'fold{fold:02d}{suffix}'
                if not src.is_file(): raise RuntimeError(f'missing E83.9.1 artifact {src}')
                dst = ROOT/'groups'/group/kind/f'fold{fold:02d}{suffix}'
                mode = link_or_copy(src, dst)
                rec = {'group': group, 'fold': fold, 'kind': kind, 'source_group': source_group,
                       'source_path': str(src), 'target_path': str(dst), 'sha256': sha(src),
                       'target_sha256': sha(dst), 'mode': mode, 'same_inode': os.stat(src).st_ino == os.stat(dst).st_ino,
                       'status': 'INHERITED_VERIFIED_FORMAL'}
                records.append(rec); fold_check['artifacts'].append(rec)
            pred = pd.read_csv(ROOT/'groups'/group/'predictions'/f'fold{fold:02d}.csv')
            rows = pred['sample_index'].to_numpy(np.int64)
            audit = json.loads((ROOT/'groups'/group/'audits'/f'fold{fold:02d}.json').read_text())
            best = __import__('torch').load(ROOT/'groups'/group/'best_checkpoints'/f'fold{fold:02d}.pt', map_location='cpu', weights_only=False)
            latest = __import__('torch').load(ROOT/'groups'/group/'latest_checkpoints'/f'fold{fold:02d}.pt', map_location='cpu', weights_only=False)
            fold_check.update({'status': 'PASS', 'test_count': len(rows), 'test_idx_exact': bool(np.array_equal(rows, split_map[fold])),
                               'unique_test_rows': bool(len(np.unique(rows)) == len(rows)),
                               'best_sha256': sha(ROOT/'groups'/group/'best_checkpoints'/f'fold{fold:02d}.pt'),
                               'latest_sha256': sha(ROOT/'groups'/group/'latest_checkpoints'/f'fold{fold:02d}.pt'),
                               'prediction_sha256': sha(ROOT/'groups'/group/'predictions'/f'fold{fold:02d}.csv'),
                               'audit_status': audit.get('status'), 'audit_best_epoch': audit.get('best_epoch'), 'latest_epoch': audit.get('latest_epoch'),
                               'best_identity_matches_audit': audit.get('checkpoint_sha256') == sha(ROOT/'groups'/group/'best_checkpoints'/f'fold{fold:02d}.pt'),
                               'latest_identity_matches_audit': audit.get('latest_sha256') == sha(ROOT/'groups'/group/'latest_checkpoints'/f'fold{fold:02d}.pt'),
                               'checkpoint_test_idx_exact': bool(np.array_equal(np.asarray(best.get('test_idx', []), dtype=np.int64), split_map[fold])),
                               'latest_test_idx_exact': bool(np.array_equal(np.asarray(latest.get('test_idx', []), dtype=np.int64), split_map[fold]))})
            if not all(fold_check[k] for k in ('test_idx_exact','unique_test_rows','audit_status','best_identity_matches_audit','latest_identity_matches_audit','checkpoint_test_idx_exact','latest_test_idx_exact')):
                raise RuntimeError(f'inherited identity failed for {group} fold {fold}: {fold_check}')
            checks.append(fold_check)
        folds[group] = checks
    inheritance = {'experiment': 'Experiment 83.9.2', 'status': 'PASS', 'source_experiment': 'E83.9.1',
                   'source_policy': 'real E83.9.1 Best/Latest/prediction/audit artifacts verified by SHA and checkpoint identities',
                   'record_count': len(records), 'groups': folds, 'records': records}
    (ROOT/'audits/inheritance_audit.json').write_text(json.dumps(inheritance, indent=2) + '\n')
    print(json.dumps({'status':'PASS','record_count':len(records),'group_fold_positions':sum(len(v) for v in folds.values())}, indent=2))
    print('INHERITANCE_PASS')

if __name__ == '__main__': main()
