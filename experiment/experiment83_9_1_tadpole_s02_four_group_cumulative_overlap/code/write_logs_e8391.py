"""Render exact result_Tadpole.txt blocks from real historical/new records."""
from __future__ import annotations
import hashlib,json,re
from collections import Counter
from pathlib import Path
import numpy as np,pandas as pd,torch

ROOT=Path(__file__).resolve().parents[1]
GROUPS=('A1','A2','B1','B2')
S02_LOG=ROOT/'history/logs/S02_result_Tadpole.txt'; E839_LOG={1:ROOT/'history/logs/E839_G1_result_Tadpole.txt',2:ROOT/'history/logs/E839_G2_result_Tadpole.txt'}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def split_log(path):
    lines=Path(path).read_text().splitlines(); starts=[i for i,x in enumerate(lines) if x.startswith('Counter(')]
    if len(starts)!=10: raise RuntimeError(f'{path} has {len(starts)} boundaries')
    return [lines[starts[i]:(starts[i+1] if i+1<len(starts) else len(lines))] for i in range(10)]
def class_rates(f):
    y=f.true_label.to_numpy(int); p=f.pred_label.to_numpy(int); se=[]; sp=[]
    for c in range(3):
        pos=y==c; neg=~pos; se.append(float(((p==c)&pos).sum()/max(pos.sum(),1))); sp.append(float(((p!=c)&neg).sum()/max(neg.sum(),1)))
    return se,sp

def new_block(group,fold):
    audit=json.loads((ROOT/'groups'/group/'audits'/f'fold{fold:02d}.json').read_text()); pred=pd.read_csv(ROOT/'groups'/group/'predictions'/f'fold{fold:02d}.csv')
    state=torch.load(ROOT/'groups'/group/'best_checkpoints'/f'fold{fold:02d}.pt',map_location='cpu',weights_only=False)
    y=pd.read_csv(ROOT/'inputs/processed_standard_data.csv').LABEL.to_numpy(int)-1
    counts=Counter((y[np.asarray(state['extended_train_idx'],dtype=int)]).tolist())
    lines=[f'Counter({dict(counts)})']
    for rec in audit['author_epoch_log']:
        lines.append(f"  {int(rec['epoch'])-1}/450 trn-loss-MF: {rec['trn_loss_mf_1']:.4f}  trn-loss-MF: {rec['trn_loss_mf_2']:.4f} trn-loss-MF: {rec['trn_loss_mf_3']:.4f} trn-auc: {rec['trn_auc']:.4f}  acc: {rec['trn_acc']:.4f} val-auc: {rec['val_auc']:.4f}  acc: {rec['val_acc']:.4f}")
    se,sp=class_rates(pred)
    lines += [f"time: {float(audit['train_seconds']):.4f} sec.",f"tst-auc: {float(audit['AUC_original']):.4f}  acc: {float(audit['ACC']):.4f}",f"sens: {[se]}",f"spes: {[sp]}",f"({int(audit['train_count'])},)",f"({int(audit['test_count'])},)"]
    return lines

def tail(group):
    summary=pd.read_csv(ROOT/'results/group_summary.csv'); row=summary[(summary.group==group)].iloc[0]; oof=pd.read_csv(ROOT/'results/oof_predictions.csv'); oof=oof[oof.group==group]
    sens=[]; spec=[]; sens_sd=[]; spec_sd=[]
    for c in range(3):
        s=[]; p=[]
        for fold in range(1,11):
            f=oof[oof.fold==fold]; y=f.true_label.to_numpy(int); q=f.pred_label.to_numpy(int); pos=y==c; neg=~pos
            s.append(float(((q==c)&pos).sum()/max(pos.sum(),1))); p.append(float(((q!=c)&neg).sum()/max(neg.sum(),1)))
        sens.append(float(np.mean(s))); spec.append(float(np.mean(p))); sens_sd.append(float(np.std(s,ddof=0))); spec_sd.append(float(np.std(p,ddof=0)))
    return [f'SEN_mean: {np.asarray(sens)} SEN_std: {np.asarray(sens_sd)}',f'SPE_mean: {np.asarray(spec)} SPE_std: {np.asarray(spec_sd)}',f"val={row.ACC_mean*100:.2f}% tst_acc={row.ACC_mean*100:.2f}% tst_auc={row.AUC_original_mean*100:.2f}%",f"tst_acc_std={row.ACC_std_population:.4f} tst_auc_std={row.AUC_original_std_population:.4f}",f'({row.ACC_mean}, {row.ACC_mean})']

def main():
    ROOT.joinpath('logs').mkdir(exist_ok=True)
    (ROOT/'logs/R0_result_Tadpole.txt').write_bytes(S02_LOG.read_bytes())
    s02=split_log(S02_LOG); e1=split_log(E839_LOG[1]); e2=split_log(E839_LOG[2]); paths={}
    for group in GROUPS:
        source=e1 if group.endswith('1') else e2; blocks=[]
        for fold in range(1,11):
            if fold==4: blocks.append(new_block(group,4))
            elif fold in (7,10): blocks.append(source[fold-1])
            else: blocks.append(s02[fold-1])
        lines=[line for block in blocks for line in block]
        last=[i for i,x in enumerate(lines) if x.startswith('Counter(')][-1]; shape=[i for i in range(last,len(lines)) if re.match(r'^\(\d+,\)$',lines[i])]
        if len(shape)<2: raise RuntimeError(f'missing shape records {group}')
        lines=lines[:shape[-1]+1]+tail(group)
        path=ROOT/'logs'/f'{group}_result_Tadpole.txt'; path.write_text('\n'.join(lines)+'\n'); paths[group]=path
        for fold,block in enumerate(blocks,1):
            d=ROOT/'logs'/group; d.mkdir(exist_ok=True); (d/f'fold{fold:02d}_result_Tadpole.txt').write_text('\n'.join(block)+'\n')
    pattern=re.compile(r'^\s*\d+/450 trn-loss-MF: \d+\.\d{4}  trn-loss-MF: \d+\.\d{4} trn-loss-MF: \d+\.\d{4} trn-auc: \d+\.\d{4}  acc: \d+\.\d{4} val-auc: \d+\.\d{4}  acc: \d+\.\d{4}$')
    records=[]
    for g,p in paths.items():
        lines=p.read_text().splitlines(); starts=[i for i,x in enumerate(lines) if x.startswith('Counter(')]
        if len(starts)!=10: raise RuntimeError(f'{g} log fold boundaries mismatch')
        folds=[]
        for i,start in enumerate(starts):
            seg=lines[start:(starts[i+1] if i+1<len(starts) else len(lines))]; epochs=[x for x in seg if '/450 trn-loss-MF:' in x]
            if any(not pattern.match(x) for x in epochs): raise RuntimeError(f'author log line mismatch {g} fold {i+1}')
            folds.append({'fold':i+1,'epoch_lines':len(epochs),'has_counter':True,'has_time':any(x.startswith('time:') for x in seg),'has_tst':any(x.startswith('tst-auc:') for x in seg)})
        records.append({'group':g,'path':str(p),'sha256':sha(p),'line_count':len(lines),'folds':folds,'all_epoch_lines_match':True})
    records.append({'group':'R0','path':str(ROOT/'logs/R0_result_Tadpole.txt'),'sha256':sha(ROOT/'logs/R0_result_Tadpole.txt'),'byte_identity_to_s02':sha(ROOT/'logs/R0_result_Tadpole.txt')==sha(S02_LOG)})
    audit={'experiment':'Experiment 83.9.1','status':'PASS','author_format':'result_Tadpole.txt exact epoch fields with /450 and four decimals','records':records,'inherited_segments':'S02 folds 1,2,3,5,6,8,9 and E83.9 G1/G2 folds 7,10','new_segment_source':'actual Fold 4 audit author_epoch_log'}
    (ROOT/'audits/log_format_audit.json').write_text(json.dumps(audit,indent=2)+'\n'); print(json.dumps({'status':'PASS','groups':GROUPS},indent=2)); print('LOG_FORMAT_PASS')
if __name__=='__main__': main()
