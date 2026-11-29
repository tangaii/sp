"""Archive and verify the 36 inherited fold positions for E83.9.1."""
from __future__ import annotations
import hashlib, json, os, shutil
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
S02=Path('/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/groups/S02')
E839=Path('/model/spromptgl/experiment/experiment83_9_tadpole_s02_two_group_overlap/groups')
INHERITED=(1,2,3,5,6,7,8,9,10)
S02_FOLDS=(1,2,3,5,6,8,9)
GROUPS=('A1','A2','B1','B2')

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def link_or_copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        if sha(dst)!=sha(src): raise RuntimeError(f'existing inherited target differs {dst}')
        return 'existing'
    try:
        os.link(src,dst)
        return 'hardlink'
    except OSError:
        shutil.copy2(src,dst)
        return 'copy'

def main():
    hist=ROOT/'history'
    for label,src in [('S02',S02),('E839_G1',E839/'G1'),('E839_G2',E839/'G2')]:
        dest=hist/label
        for fold in ((1,2,3,4,5,6,7,8,9,10) if label=='S02' else (7,10)):
            for kind in ('best_checkpoints','latest_checkpoints','predictions','audits'):
                for ext in ('.pt','.csv','.json'):
                    s=src/kind/f'fold{fold:02d}{ext}'
                    if s.is_file():
                        link_or_copy(s,dest/kind/s.name)
        # Preserve exact historical author logs when present.
        for s in src.parent.parent.glob('logs/*.txt') if False else []: pass
    records=[]
    for group in GROUPS:
        source_group='E839_G1' if group.endswith('1') else 'E839_G2'
        for fold in INHERITED:
            if fold in S02_FOLDS:
                source_label='S02'; source_group_name='S02'
            else:
                source_label=source_group; source_group_name='G1' if source_group.endswith('G1') else 'G2'
            source_root=hist/source_label
            for kind in ('best_checkpoints','latest_checkpoints','predictions','audits'):
                suffix='.pt' if 'checkpoints' in kind else ('.csv' if kind=='predictions' else '.json')
                src=source_root/kind/f'fold{fold:02d}{suffix}'
                dst=ROOT/'groups'/group/kind/f'fold{fold:02d}{suffix}'
                if not src.is_file(): raise RuntimeError(f'missing historical artifact {src}')
                mode=link_or_copy(src,dst)
                records.append({'group':group,'fold':fold,'kind':kind,'source_label':source_label,
                                'source_group':source_group_name,'source_path':str(src),'target_path':str(dst),
                                'sha256':sha(src),'mode':mode,'status':'INHERITED'})
    # Preserve source logs in a self contained archive for the later exact log renderer.
    for name,src in [('S02','/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/logs/S02_result_Tadpole.txt'),
                     ('E839_G1','/model/spromptgl/experiment/experiment83_9_tadpole_s02_two_group_overlap/logs/G1_result_Tadpole.txt'),
                     ('E839_G2','/model/spromptgl/experiment/experiment83_9_tadpole_s02_two_group_overlap/logs/G2_result_Tadpole.txt')]:
        s=Path(src); d=hist/'logs'/f'{name}_result_Tadpole.txt'; d.parent.mkdir(parents=True,exist_ok=True); link_or_copy(s,d)
    split=json.loads((ROOT/'inputs/split_indices.json').read_text())['splits']
    split_map={int(x['fold']):np.asarray(x['test_idx'],dtype=np.int64) for x in split}
    inheritance={'experiment':'Experiment 83.9.1','status':'PASS','source_policy':'real historical checkpoint/prediction/audit files archived by SHA','records':records,'folds':{}}
    for group in GROUPS:
        checks=[]
        for fold in range(1,11):
            if fold==4: continue
            pred=pd.read_csv(ROOT/'groups'/group/'predictions'/f'fold{fold:02d}.csv')
            rows=pred['sample_index'].to_numpy(np.int64)
            checks.append({'fold':fold,'status':'PASS','test_count':len(rows),'test_idx_exact':bool(np.array_equal(rows,split_map[fold])),'unique':len(np.unique(rows))==len(rows),'source_status':next(r['source_label'] for r in records if r['group']==group and r['fold']==fold and r['kind']=='predictions')})
            if not checks[-1]['test_idx_exact'] or not checks[-1]['unique']:
                raise RuntimeError(f'inherited prediction rows differ for {group} fold {fold}')
        inheritance['folds'][group]=checks
    (ROOT/'audits/inheritance_audit.json').write_text(json.dumps(inheritance,indent=2)+'\n')
    print(json.dumps({'status':'PASS','record_count':len(records),'groups':GROUPS},indent=2))
    print('INHERITANCE_PASS')
if __name__=='__main__': main()
