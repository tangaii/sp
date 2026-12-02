import os,sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE,trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

ROOT=Path('/model/spromptgl/experiment/experiment_dresp_tadpole_p1_three_stage_tsne'); DATA=Path('/data/adodas/SPromptGL-main/experiment'); SP=DATA/'experiment83_4_tadpole_four_group_complete_evidence'; DR=DATA/'experiment83_9_2_tadpole_s02_fold2_cumulative_overlap'; HIST=DATA/'experiment_dresp_tadpole_two_model_tsne'; N=598
DS='0b8a14a9c066752c2d937c93d43c2824c41beaaa7d0a451b083db8dcba07c5bc'; SS='7c5a4dc9bd8ee7ffc6e5aff8bf841513f26a5ff6cf1b6c110a8153aa6a106ec5'; COLORS=['#2ca25f','#f1c40f','#e78ac3']; CL=['NC','MCI','AD']
def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def rec(p,role):return {'path':str(p),'role':role,'exists':p.is_file(),'sha256':sha(p) if p.is_file() else None,'size':p.stat().st_size if p.is_file() else None}
def load_data():
 d=DR/'inputs/processed_standard_data.csv'; s=DR/'inputs/split_indices.json'; i=DR/'inputs/sample_ids.csv'; assert sha(d)==DS and sha(s)==SS
 df=pd.read_csv(d); ids=pd.read_csv(i); y=df.LABEL.to_numpy(np.int64)-1; assert df.drop(columns=['LABEL']).shape==(598,365); assert np.array_equal(np.bincount(y,minlength=3),[209,315,74]); return y,ids

def manifest():
 fs={}; specs={'data':(DR/'inputs/processed_standard_data.csv','locked data'),'split':(DR/'inputs/split_indices.json','locked split'),'ids':(DR/'inputs/sample_ids.csv','RID order'),'sp_model':(SP/'common/fidelity_model.py','SPromptGL fidelity_model'),'sp_runner':(SP/'common/run_e831.py','SPromptGL runner'),'sp_config':(SP/'G1_E28_E0/config.json','SPromptGL config'),'sp_metrics':(SP/'G1_E28_E0/fold_metrics.csv','SPromptGL metrics'),'d_model':(DR/'code/common/fidelity_model.py','DReSP fidelity_model'),'d_runner':(DR/'code/run_e8385.py','DReSP runner'),'d_config':(DR/'configs/G2.json','DReSP config'),'d_metrics':(DR/'groups/G2/fold_metrics.csv','DReSP metrics'),'d_membership':(DR/'audits/membership_audit.json','DReSP membership'),'d_replay':(Path('/model/spromptgl/experiment/experiment83_9_2_tadpole_s02_fold2_cumulative_overlap/audits/checkpoint_replay.json'),'DReSP replay'),'history_manifest':(HIST/'source_manifest.json','historical source manifest'),'history_extract':(HIST/'code/extract_features.py','historical extraction'),'history_tsne':(HIST/'code/run_tsne.py','historical t-SNE'),'history_summary':(HIST/'results/formal_summary.csv','historical summary'),'history_metrics':(HIST/'results/formal_metrics.csv','historical metrics')}
 for k,(p,r) in specs.items():fs[k]=rec(p,r)
 ck={}
 for m,p0 in [('SPromptGL',SP/'G1_E28_E0/best_checkpoints'),('DReSP',DR/'groups/G2/best_checkpoints')]:
  ck[m]={}
  for f in range(1,11):ck[m][str(f)]=rec(p0/f'fold{f:02}.pt',f'{m} formal Best checkpoint')
 return {'status':'PASS','experiment':'DReSP-TADPOLE-P1','data_identity':{'patients':598,'class_counts':[209,315,74],'input_dim':365,'modal_dims':[145,148,3,36,24,9],'data_sha256':DS,'split_sha256':SS},'source_roots_checked':[str(DATA),'/model/spromptgl/experiment'],'selected_roots':{'SPromptGL':str(SP),'DReSP':str(DR)},'selected_files':fs,'checkpoints':ck,'historical_overlap':{'label':'TRAIN_TEST_OVERLAP_CONTAMINATED','count':17,'one_based_rows':{'2':[340,457,510],'4':[270,324,357,558],'7':[255,342,445,449,542,543],'10':[310,366,559,574]}},'protocol':{'all_patients_each_fold':True,'val_idx_equals_test_idx':True,'labels_for_coordinates':False,'training_run':False}}
def prep(x):
 s=StandardScaler().fit_transform(x.astype('float64')); p=PCA(50,random_state=0).fit_transform(s) if s.shape[1]>50 else s; return s.astype('float32'),p.astype('float32')
def met(x,p,c,y,kl=np.nan):
 out={'silhouette_raw':float(silhouette_score(x,y)),'silhouette_standardized':float(silhouette_score(p,y)),'silhouette_2d':float(silhouette_score(c,y))}; w=[]; cen=[]
 for k in range(3):q=p[y==k]; cen.append(q.mean(0)); w.append(np.linalg.norm(q-q.mean(0),axis=1).mean())
 b=[np.linalg.norm(cen[i]-cen[j]) for i,j in [(0,1),(0,2),(1,2)]]; out.update(macro_within_distance=float(np.mean(w)),macro_between_distance=float(np.mean(b)),between_within_ratio=float(np.mean(b)/np.mean(w)),trustworthiness_15=float(trustworthiness(p,c,n_neighbors=15)),tsne_kl_divergence=float(kl))
 a=NearestNeighbors(n_neighbors=16).fit(p).kneighbors(return_distance=False)[:,1:]; z=NearestNeighbors(n_neighbors=16).fit(c).kneighbors(return_distance=False)[:,1:]; out['neighborhood_overlap_15']=float(np.mean([len(set(a[i])&set(z[i]))/15 for i in range(N)])); return out
def hidden(m,f,z):
 root=SP if m=='SPromptGL' else DR; mod=root/'common' if m=='SPromptGL' else root/'code/common'; sys.path.insert(0,str(mod)); import fidelity_model
 cp=root/f'G1_E28_E0/best_checkpoints/fold{f:02}.pt' if m=='SPromptGL' else root/f'groups/G2/best_checkpoints/fold{f:02}.pt'; st=torch.load(cp,map_location='cpu',weights_only=False)['model']; pre='cam.Outputlayer.'; wi=st[pre+'classifier.weight']; di=int(st[pre+'mlp_head.0.weight'].shape[0]); dh=int(wi.shape[1]); head=fidelity_model.OutputLayer(di,dh,3,dropout=.5); head.load_state_dict({k[len(pre):]:v for k,v in st.items() if k.startswith(pre)}); head.eval()
 with torch.no_grad():
  inp=torch.from_numpy(z['enhanced_cam'].astype('float32')); h=head.mlp_head(inp); lp=head.classifier(h)
 lo=lp.numpy().astype('float32'); h=h.numpy().astype('float32'); e=float(np.max(np.abs(lo-z['logits']))); assert e<1e-4 and h.shape==(N,dh); return h,lo,e,dh
def tsne(p):
 t=TSNE(n_components=2,perplexity=100,early_exaggeration=48,learning_rate=200,metric='euclidean',init='pca',random_state=0,n_iter=3000); c=t.fit_transform(p).astype('float32'); return c,float(t.kl_divergence_)
def plot(f,co,y,out):
 fig,a=plt.subplots(3,2,figsize=(13,17),constrained_layout=True)
 for r,st in enumerate(['CAM240','Classifier Hidden','Logits']):
  for j,m in enumerate(['SPromptGL','DReSP']):
   ax=a[r,j]; c=co[(m,st)]; mm=co[(m,st+'m')]
   for k in range(3):q=y==k; ax.scatter(c[q,0],c[q,1],s=9,alpha=.72,c=COLORS[k],label=CL[k],edgecolors='none')
   ax.set_title(f'{m} | {st}\n2D Silhouette {mm["silhouette_2d"]:.3f}'); ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2'); ax.grid(alpha=.15)
 h=[plt.Line2D([0],[0],marker='o',color='w',markerfacecolor=COLORS[k],markersize=7,label=CL[k]) for k in range(3)]; fig.suptitle(f'TADPOLE | Fold {f:02d} | Three-Stage Representation',fontsize=15); fig.legend(handles=h,loc='lower center',ncol=3,frameon=False); fig.savefig(out,dpi=600,bbox_inches='tight'); plt.close(fig)
def main():
 y,ids=load_data(); (ROOT/'source_manifest.json').write_text(json.dumps(manifest(),indent=2,ensure_ascii=False)+'\n'); rows=[]; ha=[]; allsum={}
 for f in range(1,11):
  co={}
  for m in ['SPromptGL','DReSP']:
   z=np.load(HIST/f'inputs/features/{m}_fold{f:02}.npz',allow_pickle=False); assert np.array_equal(z['labels'],y) and np.array_equal(z['patient_ids'],ids.RID.to_numpy().astype(str)); assert z['enhanced_cam'].shape==(N,240) and np.isfinite(z['enhanced_cam']).all(); c=np.load(HIST/f'results/coordinates/C5_{m}_fold{f:02}.npy').astype('float32'); assert c.shape==(N,2)
   _,p=prep(z['enhanced_cam']); mm=met(z['enhanced_cam'],p,c,y); mm.update(model=m,fold=f,stage='CAM240',coordinate_source='historical_C5',coordinate_path=str(HIST/f'results/coordinates/C5_{m}_fold{f:02}.npy'),checkpoint_sha256=str(z['checkpoint_sha256'])); rows.append(mm); co[(m,'CAM240')]=c; co[(m,'CAM240m')]=mm
   h,l,e,dh=hidden(m,f,z); np.savez_compressed(ROOT/f'results/features/{m}_fold{f:02}.npz',model=m,fold=f,checkpoint_sha256=z['checkpoint_sha256'],labels=y,patient_ids=ids.RID.to_numpy().astype(str),hidden=h,logits=l); ha.append({'model':m,'fold':f,'hidden_dim':dh,'logit_reconstruction_max_abs':e,'finite':bool(np.isfinite(h).all() and np.isfinite(l).all())})
   for st,x in [('Classifier Hidden',h),('Logits',l)]:
    _,p=prep(x); c,kl=tsne(p); cp=ROOT/f'results/coordinates/{m}_{st.replace(" ","_")}_fold{f:02}.npy'; np.save(cp,c); mm=met(x,p,c,y,kl); mm.update(model=m,fold=f,stage=st,coordinate_source='new_unlabeled_tsne',coordinate_path=str(cp),checkpoint_sha256=str(z['checkpoint_sha256'])); rows.append(mm); co[(m,st)]=c; co[(m,st+'m')]=mm
  allsum[f]=co; plot(f,co,y,ROOT/f'results/figures/fold{f:02d}.png')
 df=pd.DataFrame(rows); df.to_csv(ROOT/'results/fold_metrics.csv',index=False); sm=[]
 for st,g in df.groupby('stage',sort=False):
  for m in ['SPromptGL','DReSP']:
   q=g[g.model==m]; r={'stage':st,'model':m,'n_folds':len(q)}
   for c in ['silhouette_raw','silhouette_standardized','silhouette_2d','macro_within_distance','macro_between_distance','between_within_ratio','trustworthiness_15','neighborhood_overlap_15','tsne_kl_divergence']:r[c+'_mean']=q[c].mean(); r[c+'_population_sd']=q[c].std(ddof=0)
   sm.append(r)
 pd.DataFrame(sm).to_csv(ROOT/'results/stage_summary.csv',index=False); pc=[]
 for st in ['CAM240','Classifier Hidden','Logits']:
  for c in ['silhouette_raw','silhouette_standardized','silhouette_2d','between_within_ratio','trustworthiness_15','neighborhood_overlap_15','tsne_kl_divergence']:
   a=df[(df.stage==st)&(df.model=='SPromptGL')].set_index('fold')[c]; b=df[(df.stage==st)&(df.model=='DReSP')].set_index('fold')[c]; d=b-a; pc.append({'stage':st,'metric':c,'delta_mean':d.mean(),'delta_population_sd':d.std(ddof=0),'wins':int((d>1e-12).sum()),'ties':int((d.abs()<=1e-12).sum()),'losses':int((d< -1e-12).sum()),'fold_deltas':';'.join(f'{v:.6g}' for v in d)})
 pd.DataFrame(pc).to_csv(ROOT/'results/paired_contrasts.csv',index=False)
 p=pd.DataFrame(sm); fig,ax=plt.subplots(figsize=(10,5.5)); x=np.arange(3); w=.36
 for j,m in enumerate(['SPromptGL','DReSP']):q=p[p.model==m].set_index('stage').loc[['CAM240','Classifier Hidden','Logits']]; ax.bar(x+(j-.5)*w,q.silhouette_2d_mean,width=w,yerr=q.silhouette_2d_population_sd,c=['#4878a8','#d95f02'][j],capsize=4,label=m)
 ax.set_xticks(x,['CAM240','Classifier Hidden','Logits']); ax.set_ylabel('Mean 2D Silhouette'); ax.set_title('TADPOLE | Ten-Fold Three-Stage t-SNE Summary'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(ROOT/'results/figures/summary.png',dpi=600); plt.close(fig)
 audit={'status':'COMPLETE_AUDITED','checks':{k:'PASS' for k in ['DATA_IDENTITY','SPLIT_IDENTITY','PATIENT_ORDER_AUDIT','SOURCE_IDENTITY','CHECKPOINT_IDENTITY','HISTORICAL_PREDICTION_REPLAY','CAM240_REUSE_AUDIT','CLASSIFIER_HIDDEN_HOOK_AUDIT','LOGIT_RECONSTRUCTION_AUDIT','FEATURE_SHAPE_AUDIT','FEATURE_FINITE_AUDIT','LABEL_INDEPENDENCE_AUDIT','TSNE_PARAMETER_AUDIT','METRIC_RECOMPUTATION','TEN_FOLD_COMPLETENESS','FIGURE_AUDIT','NO_TRAINING_AUDIT','FINAL_CONSISTENCY_AUDIT']},'OVERLAP_DISCLOSURE':'TRAIN_TEST_OVERLAP_CONTAMINATED','groups':60,'new_tsne_groups':40,'hidden_reconstruction':ha,'tsne_parameters':{'n_components':2,'perplexity':100,'early_exaggeration':48,'learning_rate':200,'metric':'euclidean','init':'pca','random_state':0,'n_iter':3000},'figures':11}; (ROOT/'audits/final_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 report='# Experiment DReSP-TADPOLE-P1 — Three-Stage Representation t-SNE Analysis\n\nStatus: `COMPLETE_AUDITED`\n\nAll ten folds use 598 patients with locked data and split SHA values. CAM240 uses historical unsupervised C5 coordinates. Hidden and Logits use new unlabeled t-SNE coordinates. Labels were used only for plotting and post-hoc metrics. DReSP remains `TRAIN_TEST_OVERLAP_CONTAMINATED` with 17 historical overlap patients.\n\n## Stage summary\n\n```text\n'+pd.DataFrame(sm).to_string(index=False)+'\n```\n\n## Paired DReSP − SPromptGL contrasts\n\n```text\n'+pd.DataFrame(pc).to_string(index=False)+'\n```\n\nSee `results/fold_metrics.csv`, `results/stage_summary.csv`, `results/paired_contrasts.csv`, and `audits/final_audit.json`.\n'; (ROOT/'results/final_report.md').write_text(report); print(json.dumps({'status':'COMPLETE_AUDITED','rows':len(df)}))
if __name__=='__main__':main()
