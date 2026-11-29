"""Independent Best/Latest replay for the four new Fold 2 checkpoints."""
from __future__ import annotations
import copy, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code')); sys.path.insert(0,str(ROOT/'code/common'))
import run_e8385 as runner

GROUPS=('G1','G2','G3','G4')
TARGET_ROWS=np.asarray([339,456,509],dtype=np.int64)
INHERITED=(1,3,4,5,6,7,8,9,10)

def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_state(v): return runner.sha_object(v)
def prob(logp): return logp.exp().detach().cpu().numpy()

def load_model(group,fold,state,config,device):
    model=runner.build_model(config,fold,device,spectral_stats=state['spectral_stats'])
    opts,opt_cfg=runner.make_optimizers(model,config,formal=True)
    if opt_cfg!=state['optimizer_config']: raise RuntimeError(f'optimizer config differs {group} fold {fold}')
    model.load_state_dict(state['model'],strict=True)
    for name,opt in opts.items(): opt.load_state_dict(state['optimizers'][name])
    if model.darg is not None: model.darg.enter_positive_dcr()
    return model,opts

def run_new(group,fold,x,labels,y,device):
    config=runner.group_config(group)
    audit_path=ROOT/'groups'/group/'audits'/f'fold{fold:02d}.json'
    best_path=ROOT/'groups'/group/'best_checkpoints'/f'fold{fold:02d}.pt'
    latest_path=ROOT/'groups'/group/'latest_checkpoints'/f'fold{fold:02d}.pt'
    audit=json.loads(audit_path.read_text())
    if audit.get('status')!='TRAINED': raise RuntimeError(f'new audit not TRAINED {group}')
    bsha=sha_file(best_path); lsha=sha_file(latest_path)
    if bsha!=audit['checkpoint_sha256'] or lsha!=audit['latest_sha256']: raise RuntimeError(f'checkpoint SHA mismatch {group}')
    best=torch.load(best_path,map_location='cpu',weights_only=False)
    latest=torch.load(latest_path,map_location='cpu',weights_only=False)
    model,_=load_model(group,fold,best,config,device)
    train_t=torch.as_tensor(best['extended_train_idx'],dtype=torch.long,device=device)
    dpsl_t=torch.as_tensor(best['dpsl_legal_idx'],dtype=torch.long,device=device)
    pair=best['relation_pairs'].to(device); same=best['relation_targets'].to(device)
    model.eval()
    with torch.no_grad():
        full_logp,full_aux=model(x,labels,train_t,pair,same,dpsl_enabled=True,dpsl_idx=dpsl_t)
        native_logp,native_aux=model(x,labels,train_t,pair,same,dpsl_enabled=False,dpsl_idx=dpsl_t)
        off_logp,off_aux=model(x,labels,train_t,pair,same,dpsl_enabled=True,dpsl_intervention='residual_off',dpsl_idx=dpsl_t)
    full_prob,native_prob,off_prob=prob(full_logp),prob(native_logp),prob(off_logp)
    full_pred,native_pred,off_pred=[z.argmax(1).detach().cpu().numpy() for z in (full_logp,native_logp,off_logp)]
    residual=full_aux.get('dpsl',{}).get('residual')
    ratio=full_aux.get('dpsl',{}).get('residual_ratio')
    if residual is None: residual=torch.zeros_like(native_aux['cam'])
    if ratio is None: ratio=torch.zeros(len(full_pred),device=device)
    excluded=np.asarray(best.get('dpsl_excluded_rows',[]),dtype=np.int64)
    off_equal=bool(torch.equal(off_logp,native_logp))
    if not off_equal: raise RuntimeError(f'residual-off is not Native {group}')
    added=np.asarray(best.get('added_idx',[]),dtype=np.int64)
    if group in ('G1','G3') and added.size:
        rt=torch.as_tensor(added,device=device)
        if torch.count_nonzero(residual[rt]).item()!=0 or not torch.equal(full_logp[rt],native_logp[rt]):
            raise RuntimeError(f'masked residual failed {group}')
    if group in ('G2','G4') and added.size:
        allowed=model.dpsl.spectrum.allowed.detach().cpu().numpy()
        if not bool(allowed[added].all()) or not torch.isfinite(full_aux['enhanced_cam'][torch.as_tensor(added,device=device)]).all().item():
            raise RuntimeError(f'extended residual scope failed {group}')
    pred_path=ROOT/'groups'/group/'predictions'/f'fold{fold:02d}.csv'
    stored=pd.read_csv(pred_path).set_index('sample_index')
    test_rows=np.asarray(best['test_idx'],dtype=np.int64)
    if not np.array_equal(stored.loc[test_rows,'pred_label'].to_numpy(np.int64),full_pred[test_rows]): raise RuntimeError(f'prediction replay differs {group}')
    stored_prob=stored.loc[test_rows,['prob_NC','prob_MCI','prob_AD']].to_numpy(float)
    if not np.allclose(stored_prob,full_prob[test_rows],atol=2e-6,rtol=0): raise RuntimeError(f'probability replay differs {group}')
    target=[]
    residual_norm=residual.detach().norm(dim=1).cpu().numpy(); ratio_np=ratio.detach().cpu().numpy()
    for row in TARGET_ROWS:
        target.append({'group':group,'fold':fold,'sample_index':int(row),'is_added':bool(row in set(added.tolist())),
                       'native_pred':int(native_pred[row]),'full_pred':int(full_pred[row]),'residual_off_pred':int(off_pred[row]),
                       'native_prob_NC':float(native_prob[row,0]),'native_prob_MCI':float(native_prob[row,1]),'native_prob_AD':float(native_prob[row,2]),
                       'full_prob_NC':float(full_prob[row,0]),'full_prob_MCI':float(full_prob[row,1]),'full_prob_AD':float(full_prob[row,2]),
                       'residual_ratio':float(ratio_np[row]),'residual_l2':float(residual_norm[row]),
                       'dpsl_legal':bool(row in set(best['dpsl_legal_idx'])),'residual_allowed':bool(row not in set(excluded.tolist()))})
    def next_hashes(state):
        m,opts=load_model(group,fold,state,config,device)
        def reset():
            if m.darg is not None:
                for graph in m.gfr.graphs:
                    for attr in ('score431','last_score','last_mask'):
                        if hasattr(graph,attr): delattr(graph,attr)
                m.darg.core.last={}
        def step():
            reset(); m.load_state_dict(state['model'],strict=True)
            for name,opt in opts.items(): opt.load_state_dict(copy.deepcopy(state['optimizers'][name]))
            runner.historical.restore_rng(state['rng']); m.train(); runner.zero_optimizers(opts)
            _,aux=m(x,labels,train_t,pair,same,dpsl_enabled=True,dpsl_idx=dpsl_t)
            kind=runner.active_supervision_kind(config,int(state['epoch'])+1); coeff=runner.configured_supervision_coefficient(config)
            _,hist_total,_,_=runner.historical_loss(aux,labels,train_t,m,kind,coeff)
            runner.dpsl_optimizer_step(m,opts,hist_total,aux['scmr_objectives'],float(config.get('dpsl_shared_cap',.001)))
            return sha_state(m.state_dict()),sha_state({n:o.state_dict() for n,o in opts.items()}),sha_state(runner.historical.capture_rng_state())
        first=step(); second=step(); return first,second
    first,second=next_hashes(latest)
    seal=json.loads((ROOT/'audits'/f'training_seal_{group.lower()}.json').read_text())
    impl_match=bool(audit['implementation_sha256']==seal['implementation_sha256'])
    if not impl_match: raise RuntimeError(f'implementation seal mismatch {group}')
    budgets=[float(x.get('shared_cap',0)) for x in audit.get('gradient_budget_history',[])]
    actual=[]
    for item in audit.get('gradient_budget_history',[]):
        cam=item.get('families',{}).get('cam',{})
        if 'total_applied' in cam and 'historical' in cam: actual.append(float(cam['total_applied'])/max(float(cam['historical']),1e-30))
    report={'group':group,'fold':fold,'status':'PASS','best_sha256':bsha,'latest_sha256':lsha,
      'prediction_replay_exact':True,'prediction_probability_max_abs':float(np.max(np.abs(stored_prob-full_prob[test_rows]))),
      'residual_off_exact_native':off_equal,'residual_off_native_logit_max_abs':float((off_logp-native_logp).abs().max()),
      'added_residual_zero':bool(group in ('G1','G3') and torch.count_nonzero(residual[torch.as_tensor(added,device=device)]).item()==0) if added.size else None,
      'added_native_full_equal':bool(group in ('G1','G3') and torch.equal(full_logp[torch.as_tensor(added,device=device)],native_logp[torch.as_tensor(added,device=device)])) if added.size else None,
      'added_allowed':bool(group in ('G2','G4') and model.dpsl.spectrum.allowed.detach().cpu().numpy()[added].all()) if added.size else None,
      'residual_finite':bool(torch.isfinite(residual).all()),'residual_ratio_max':float(np.max(np.abs(ratio_np))),
      'residual_cap_configured':float(config['dpsl_residual_cap']),'shared_gradient_cap_configured':float(config['dpsl_shared_cap']),
      'shared_gradient_cap_observed_max':max(budgets) if budgets else 0.0,'shared_gradient_ratio_observed_max':max(actual) if actual else 0.0,
      'target_rows':target,'latest_restore':{'model_state_loaded':True,'optimizer_state_loaded':True,'epoch':int(latest['epoch']),'rng_sha256':sha_state(latest['rng'])},
      'deterministic_next_step':{'state_hash_1':first[0],'state_hash_2':second[0],'optimizer_hash_1':first[1],'optimizer_hash_2':second[1],'rng_hash_1':first[2],'rng_hash_2':second[2],'exact':first==second},
      'source_seal':{'implementation_sha256':audit['implementation_sha256'],'registered_seal_sha256':seal['implementation_sha256'],'matches_registered_seal':impl_match}}
    if not report['deterministic_next_step']['exact']: raise RuntimeError(f'Latest next step nondeterministic {group}')
    return report

def inherited_identity():
    audit=json.loads((ROOT/'audits/inheritance_audit.json').read_text())
    if audit.get('status')!='PASS': raise RuntimeError('inheritance audit is not PASS')
    records=audit['records']; out=[]
    for rec in records:
        target=Path(rec['target_path'])
        if not target.is_file() or sha_file(target)!=rec['sha256']: raise RuntimeError(f'inherited SHA mismatch {target}')
        out.append({'group':rec['group'],'fold':rec['fold'],'kind':rec['kind'],'status':'PASS','source_label':rec.get('source_group','E83.9.1'),'sha256':rec['sha256'],'target_path':str(target)})
    return {'status':'PASS','record_count':len(out),'records':out}

def main():
    runner.configure_worker(); x_np,y_np,ids,splits=runner.load_data(); device=torch.device('cuda:0'); x=torch.from_numpy(x_np).to(device); labels=torch.from_numpy(y_np).long().to(device)
    reports=[]
    for group in GROUPS:
        print(f'replay {group} fold02',flush=True); reports.append(run_new(group,2,x,labels,y_np,device))
    inherited=inherited_identity()
    out={'experiment':runner.EXPERIMENT,'status':'PASS' if all(x['status']=='PASS' and x['deterministic_next_step']['exact'] for x in reports) and inherited['status']=='PASS' else 'FAIL','new_folds':reports,'inherited':inherited}
    (ROOT/'audits/checkpoint_replay.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':out['status'],'new_folds':len(reports),'inherited_records':inherited['record_count']},indent=2)); print('CHECKPOINT_REPLAY_PASS' if out['status']=='PASS' else 'CHECKPOINT_REPLAY_FAIL')
if __name__=='__main__': main()
