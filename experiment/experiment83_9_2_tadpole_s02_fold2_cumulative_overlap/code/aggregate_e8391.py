"""Aggregate complete ten-fold metrics and patient audits for E83.9.1."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
GROUPS=('A1','A2','B1','B2')
ALL_GROUPS=('R0',)+GROUPS
OVERLAP=np.asarray([269,323,356,557,254,341,444,448,541,542,309,365,558,573],dtype=np.int64)
TARGET=np.asarray([269,323,356,557],dtype=np.int64)
S02=Path('/model/spromptgl/experiment/experiment83_8_5_2_tadpole_cognitive_strong_anchor_factorial/groups/S02')
E839=Path('/model/spromptgl/experiment/experiment83_9_tadpole_s02_two_group_overlap')

def hard_auc(y,p):
    yt=np.eye(3)[np.asarray(y,dtype=int)]; yp=np.eye(3)[np.asarray(p,dtype=int)]
    return float(roc_auc_score(yt,yp,average='macro',multi_class='ovr'))
def prob_auc(y,q):
    yt=np.eye(3)[np.asarray(y,dtype=int)]
    return float(roc_auc_score(yt,np.asarray(q,float),average='macro',multi_class='ovr'))
def metrics(f):
    y=f.true_label.to_numpy(int); p=f.pred_label.to_numpy(int); q=f[['prob_NC','prob_MCI','prob_AD']].to_numpy(float)
    return {'n':len(f),'ACC':float(np.mean(y==p)),'AUC_original':hard_auc(y,p),'AUC_probability':prob_auc(y,q),
            'OOF_correct':int(np.sum(y==p)),'correct_NC':int(np.sum((y==0)&(p==0))),
            'correct_MCI':int(np.sum((y==1)&(p==1))),'correct_AD':int(np.sum((y==2)&(p==2)))}
def read_pred(path,fold,test_idx,y):
    f=pd.read_csv(path); req={'fold','sample_index','sample_id','true_label','pred_label','prob_NC','prob_MCI','prob_AD'}
    if not req.issubset(f.columns): raise RuntimeError(f'prediction schema incomplete {path}')
    rows=f.sample_index.to_numpy(np.int64)
    if not np.array_equal(rows,test_idx) or not np.array_equal(f.fold.to_numpy(int),np.full(len(f),fold)):
        raise RuntimeError(f'prediction test order differs {path}')
    if not np.array_equal(f.true_label.to_numpy(int),y[test_idx]): raise RuntimeError(f'prediction labels differ {path}')
    return f.reset_index(drop=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    data=pd.read_csv(ROOT/'inputs/processed_standard_data.csv'); ids=pd.read_csv(ROOT/'inputs/sample_ids.csv'); y=data.LABEL.to_numpy(int)-1
    splits=json.loads((ROOT/'inputs/split_indices.json').read_text())['splits']; split_map={int(s['fold']):np.asarray(s['test_idx'],dtype=np.int64) for s in splits}
    tables={}
    source_rows=[]
    for group in ALL_GROUPS:
        tables[group]={}
        for fold in range(1,11):
            if group=='R0': path=S02/'predictions'/f'fold{fold:02d}.csv'; status='REFERENCE_S02'
            else: path=ROOT/'groups'/group/'predictions'/f'fold{fold:02d}.csv'; status='NEW_FORMAL' if fold==4 else ('INHERITED_E839' if fold in (7,10) else 'INHERITED_S02')
            f=read_pred(path,fold,split_map[fold],y); f.insert(0,'group',group); f.insert(1,'training_status',status)
            f['overlap_status']=np.where(f.sample_index.isin(OVERLAP),'TRAIN_TEST_OVERLAP_CONTAMINATED','NON_OVERLAP_PATIENT')
            tables[group][fold]=f
            source_rows.append({'group':group,'fold':fold,'training_status':status,'path':str(path),'sha256':sha(path),'test_idx_sha256':hashlib.sha256(split_map[fold].tobytes()).hexdigest()})
    out=ROOT/'results'; out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(source_rows).to_csv(out/'prediction_sources.csv',index=False)
    fold_rows=[]
    for group in ALL_GROUPS:
        for fold in range(1,11):
            f=tables[group][fold]; m=metrics(f)
            fold_rows.append({'group':group,'fold':fold,'training_status':f.training_status.iloc[0],'test_count':len(f),'test_overlap_count':int(f.sample_index.isin(OVERLAP).sum()),**m})
    fold_frame=pd.DataFrame(fold_rows); fold_frame.to_csv(out/'fold_metrics.csv',index=False)
    oof=pd.concat([tables[g][f] for g in ALL_GROUPS for f in range(1,11)],ignore_index=True)
    for group in ALL_GROUPS:
        sub=oof[oof.group==group]
        if len(sub)!=598 or sub.sample_index.nunique()!=598: raise RuntimeError(f'OOF not one-to-one {group}')
    oof.to_csv(out/'oof_predictions.csv',index=False)
    summary=[]
    for group in ALL_GROUPS:
        vals=[metrics(tables[group][fold]) for fold in range(1,11)]
        allf=pd.concat([tables[group][fold] for fold in range(1,11)],ignore_index=True); overall=metrics(allf)
        summary.append({'group':group,'subset_label':'TRAIN_TEST_OVERLAP_CONTAMINATED','patient_count':598,
            'ACC_mean':float(np.mean([v['ACC'] for v in vals])),'ACC_std_population':float(np.std([v['ACC'] for v in vals],ddof=0)),
            'AUC_original_mean':float(np.mean([v['AUC_original'] for v in vals])),'AUC_original_std_population':float(np.std([v['AUC_original'] for v in vals],ddof=0)),
            'AUC_probability_mean':float(np.mean([v['AUC_probability'] for v in vals])),'AUC_probability_std_population':float(np.std([v['AUC_probability'] for v in vals],ddof=0)),
            'OOF_correct':overall['OOF_correct'],'correct_NC':overall['correct_NC'],'correct_MCI':overall['correct_MCI'],'correct_AD':overall['correct_AD'],
            'overall_ACC_patient_level':overall['ACC'],'overall_AUC_original_patient_level':overall['AUC_original'],'overall_AUC_probability_patient_level':overall['AUC_probability']})
    pd.DataFrame(summary).to_csv(out/'group_summary.csv',index=False)
    # Reference summaries from the completed E83.9 artifact, used only as historical descriptive comparators.
    ref=pd.read_csv(E839/'results/group_summary.csv'); refs=[]
    for g in ('G1','G2'):
        r=ref[(ref.group==g)&(ref.subset_label=='TRAIN_TEST_OVERLAP_CONTAMINATED')].iloc[0]
        refs.append({'reference':g,'ACC_mean':float(r.ACC_mean),'ACC_std_population':float(r.ACC_std_population),'AUC_original_mean':float(r.AUC_original_mean),'AUC_original_std_population':float(r.AUC_original_std_population),'OOF_correct':int(r.OOF_correct)})
    json.dump({'S02':next({'ACC_mean':x['ACC_mean'],'ACC_std_population':x['ACC_std_population'],'AUC_original_mean':x['AUC_original_mean'],'AUC_original_std_population':x['AUC_original_std_population'],'OOF_correct':x['OOF_correct']} for x in summary if x['group']=='R0'),'E83.9':refs},open(out/'history_reference_metrics.json','w'),indent=2)
    summary_idx={r['group']:r for r in summary}
    contrast=[]
    pairs=(('A2','A1','A2-A1'),('B2','B1','B2-B1'),('A1','B1','A1-B1'),('A2','B2','A2-B2'))
    for left,right,label in pairs:
        l,r=summary_idx[left],summary_idx[right]
        contrast.append({'comparison':label,'subset_label':'TRAIN_TEST_OVERLAP_CONTAMINATED','left':left,'right':right,'ACC_mean_left':l['ACC_mean'],'ACC_mean_right':r['ACC_mean'],'ACC_delta':l['ACC_mean']-r['ACC_mean'],'AUC_original_mean_left':l['AUC_original_mean'],'AUC_original_mean_right':r['AUC_original_mean'],'AUC_original_delta':l['AUC_original_mean']-r['AUC_original_mean'],'OOF_correct_left':l['OOF_correct'],'OOF_correct_right':r['OOF_correct'],'OOF_correct_delta':l['OOF_correct']-r['OOF_correct']})
    a=contrast[0]; b=contrast[1]
    contrast.append({'comparison':'(A2-A1)-(B2-B1)','subset_label':'TRAIN_TEST_OVERLAP_CONTAMINATED','left':'A2-A1','right':'B2-B1','ACC_delta':a['ACC_delta']-b['ACC_delta'],'AUC_original_delta':a['AUC_original_delta']-b['AUC_original_delta'],'OOF_correct_delta':a['OOF_correct_delta']-b['OOF_correct_delta']})
    # Relative rows to S02 and E83.9 historical group metrics.
    r0=summary_idx['R0']
    for g in GROUPS:
        r=summary_idx[g]
        contrast.append({'comparison':f'{g}-S02','subset_label':'TRAIN_TEST_OVERLAP_CONTAMINATED','left':g,'right':'R0','ACC_mean_left':r['ACC_mean'],'ACC_mean_right':r0['ACC_mean'],'ACC_delta':r['ACC_mean']-r0['ACC_mean'],'AUC_original_mean_left':r['AUC_original_mean'],'AUC_original_mean_right':r0['AUC_original_mean'],'AUC_original_delta':r['AUC_original_mean']-r0['AUC_original_mean'],'OOF_correct_left':r['OOF_correct'],'OOF_correct_right':r0['OOF_correct'],'OOF_correct_delta':r['OOF_correct']-r0['OOF_correct']})
    pd.DataFrame(contrast).to_csv(out/'paired_contrasts.csv',index=False)
    # New Fold 4 target patient table. Replay contains Native/Full and residual details.
    replay=json.loads((ROOT/'audits/checkpoint_replay.json').read_text()) if (ROOT/'audits/checkpoint_replay.json').is_file() else None
    if replay is None: raise RuntimeError('run checkpoint replay before target aggregation')
    replay_by={(x['group'],x['sample_index']):x for report in replay['new_folds'] for x in report['target_rows']}
    s02=tables['R0'][4].set_index('sample_index')
    target_rows=[]
    for row in TARGET:
        rec={'row_number_1based':int(row+1),'sample_index_0based':int(row),'RID':int(ids.iloc[row].RID),'true_label':int(y[row]),'S02_pred':int(s02.loc[row,'pred_label']),'S02_native_pred':int(s02.loc[row].get('native_pred_label',s02.loc[row,'pred_label']))}
        relation_counts={}
        for g in GROUPS:
            xrec=replay_by[(g,int(row))]
            ck=torch.load(ROOT/'groups'/g/'best_checkpoints/fold04.pt',map_location='cpu',weights_only=False)
            pair=ck['relation_pairs'].numpy(); relation_counts[g]=int(np.sum(pair==row))
            rec.update({f'{g}_pred':xrec['full_pred'],f'{g}_native_pred':xrec['native_pred'],f'{g}_full_prob_NC':xrec['full_prob_NC'],f'{g}_full_prob_MCI':xrec['full_prob_MCI'],f'{g}_full_prob_AD':xrec['full_prob_AD'],f'{g}_native_prob_NC':xrec['native_prob_NC'],f'{g}_native_prob_MCI':xrec['native_prob_MCI'],f'{g}_native_prob_AD':xrec['native_prob_AD'],f'{g}_residual_ratio':xrec['residual_ratio'],f'{g}_dpsl_legal':xrec['dpsl_legal'],f'{g}_residual_allowed':xrec['residual_allowed'],f'{g}_native_to_full_changed':bool(xrec['native_pred']!=xrec['full_pred']),f'{g}_native_to_full_corrected':bool(xrec['native_pred']!=y[row] and xrec['full_pred']==y[row]),f'{g}_native_to_full_damaged':bool(xrec['native_pred']==y[row] and xrec['full_pred']!=y[row]),f'{g}_corrected_vs_S02':bool(rec['S02_pred']!=y[row] and xrec['full_pred']==y[row]),f'{g}_damaged_vs_S02':bool(rec['S02_pred']==y[row] and xrec['full_pred']!=y[row])})
        for g,v in relation_counts.items(): rec[f'{g}_darg_relation_pair_count']=v
        if relation_counts['A1']!=relation_counts['A2'] or relation_counts['B1']!=relation_counts['B2']: raise RuntimeError(f'group pair identity differs at target {row}')
        target_rows.append(rec)
    pd.DataFrame(target_rows).to_csv(out/'target_patient_changes.csv',index=False)
    # Patient-level correction/damage audit over all OOF predictions against S02.
    base=oof[oof.group=='R0'].set_index(['sample_index']).sort_index(); changes=[]
    for g in GROUPS:
        cur=oof[oof.group==g].set_index('sample_index').sort_index()
        changes.append({'comparison':f'{g}-S02','corrected':int(((base.pred_label.to_numpy()!=base.true_label.to_numpy())&(cur.pred_label.to_numpy()==cur.true_label.to_numpy())).sum()),'damaged':int(((base.pred_label.to_numpy()==base.true_label.to_numpy())&(cur.pred_label.to_numpy()!=cur.true_label.to_numpy())).sum()),'net_correct_delta':int((cur.pred_label.to_numpy()==cur.true_label.to_numpy()).sum()-(base.pred_label.to_numpy()==base.true_label.to_numpy()).sum()),'patient_count':598})
    pd.DataFrame(changes).to_csv(out/'patient_correction_damage.csv',index=False)
    print(json.dumps({'status':'PASS','groups':ALL_GROUPS,'oof_rows':len(oof),'target_rows':len(target_rows)},indent=2)); print('AGGREGATE_PASS')
if __name__=='__main__': main()
