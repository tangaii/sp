from pathlib import Path
import numpy as np,pandas as pd,hashlib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score,silhouette_samples
from sklearn.manifold import trustworthiness
from scipy.spatial.distance import cdist
R=Path(__file__).resolve().parents[1];P1=Path('/model/spromptgl/experiment/experiment_dresp_tadpole_p1_three_stage_tsne');P0=Path('/model/spromptgl/experiment/experiment_dresp_tadpole_two_model_tsne')
y=pd.read_csv('/data/adodas/SPromptGL-main/experiment/experiment83_9_2_tadpole_s02_fold2_cumulative_overlap/inputs/processed_standard_data.csv')['LABEL'].to_numpy(int)-1
old=pd.read_csv(P1/'results/fold_metrics.csv'); old0=pd.read_csv(P0/'results/formal_metrics.csv'); rows=[]
def knn(x,k):
 d=cdist(x,x,'sqeuclidean');np.fill_diagonal(d,np.inf);ix=np.arange(len(x));return np.array([np.lexsort((ix,r))[:k] for r in d])
def ratio(x):
 cen=[x[y==k].mean(0) for k in range(3)]; w=[np.linalg.norm(x[y==k]-cen[k],axis=1).mean() for k in range(3)];b=[np.linalg.norm(cen[a]-cen[c]) for a,c in [(0,1),(0,2),(1,2)]]
 return float(np.mean(w)),float(np.mean(b)),float(np.mean(b)/np.mean(w)),w,b
for model in ['SPromptGL','DReSP']:
 for fold in range(1,11):
  p=P0/f'inputs/features/{model}_fold{fold:02d}.npz';z=np.load(p); stages=[('CAM240',z['native_cam'] if model=='SPromptGL' else z['enhanced_cam'],P0/f'results/coordinates/C5_{model}_fold{fold:02d}.npy'),('Classifier Hidden',np.load(P1/f'results/features/{model}_fold{fold:02d}.npz')['hidden'],P1/f'results/coordinates/{model}_Classifier_Hidden_fold{fold:02d}.npy'),('Logits',np.load(P1/f'results/features/{model}_fold{fold:02d}.npz')['logits'],P1/f'results/coordinates/{model}_Logits_fold{fold:02d}.npy')]
  for stage,x,cp in stages:
   x=np.asarray(x,float); sc=StandardScaler().fit_transform(x); c=np.load(cp).astype(float);rw,bw,rr,wi,bi=ratio(x);sw,sb,sr,swi,sbi=ratio(sc); two=ratio(c); oldr=old[(old.model==model)&(old.fold==fold)&(old.stage==stage)].iloc[0]
   if stage=='CAM240':
    oldr=old0[(old0.model==model)&(old0.fold==fold)&(old0.method=='C5')].iloc[0]
    assert hashlib.sha256(cp.read_bytes()).hexdigest()==oldr.coordinate_sha256
   row={'model':model,'fold':fold,'stage':stage,'raw_silhouette':silhouette_score(x,y),'standardized_silhouette':silhouette_score(sc,y),'2d_silhouette':silhouette_score(c,y),'raw_macro_within':rw,'raw_macro_between':bw,'raw_between_within_ratio':rr,'standardized_macro_within':sw,'standardized_macro_between':sb,'standardized_between_within_ratio':sr,'2d_macro_within':two[0],'2d_macro_between':two[1],'2d_between_within_ratio':two[2],'trustworthiness_raw_15':trustworthiness(x,c,n_neighbors=15),'trustworthiness_raw_30':trustworthiness(x,c,n_neighbors=30),'trustworthiness_standardized_15':trustworthiness(sc,c,n_neighbors=15),'trustworthiness_standardized_30':trustworthiness(sc,c,n_neighbors=30),'kl_historical_coordinate_matched':oldr.tsne_kl_divergence,'coordinate_path':str(cp),'coordinate_sha256':hashlib.sha256(cp.read_bytes()).hexdigest()}
   for k in [15,30]: row[f'neighborhood_overlap_raw_{k}']=float(np.mean([len(set(a)&set(b))/k for a,b in zip(knn(x,k),knn(c,k))]));row[f'neighborhood_overlap_standardized_{k}']=float(np.mean([len(set(a)&set(b))/k for a,b in zip(knn(sc,k),knn(c,k))]))
   for j,n in enumerate(['nc','mci','ad']): row[n+'_2d_silhouette']=float(silhouette_samples(c,y)[y==j].mean());row[n+'_raw_within']=wi[j];row[n+'_standardized_within']=swi[j]
   rows.append(row)
df=pd.DataFrame(rows);df.to_csv(R/'results/p1_corrected_fold_metrics.csv',index=False)
summ=[]
for (stage,model),g in df.groupby(['stage','model']):
 r={'stage':stage,'model':model,'n_folds':len(g)}
 for c in df.select_dtypes('number').columns:
  r[c+'_mean']=g[c].mean();r[c+'_population_sd']=g[c].std(ddof=0)
 summ.append(r)
pd.DataFrame(summ).to_csv(R/'results/p1_corrected_stage_summary.csv',index=False)
# corrections for prior reported fields and old vs corrected neighbor overlap
cor=[]
for (stage,model),g in df.groupby(['stage','model']):
 og=old[(old.stage==stage)&(old.model==model)]
 for metric,oldcol,newcol,reason in [('Neighborhood Overlap@15','neighborhood_overlap_15','neighborhood_overlap_raw_15','P1 requested representation-space overlap correction, exact deterministic euclidean neighbor sets'),('Silhouette standardized','silhouette_standardized','standardized_silhouette','Explicitly names Standardized-feature Silhouette; Hidden40 has 40 dimensions and no PCA50'),('Between/within ratio','between_within_ratio','raw_between_within_ratio','Separates high-dimensional Raw ratio from 2D ratio')]:
  if oldcol in og and newcol in g:
   cor.append({'stage':stage,'model':model,'metric':metric,'old_mean':og[oldcol].mean(),'new_mean':g[newcol].mean(),'old_population_sd':og[oldcol].std(ddof=0),'new_population_sd':g[newcol].std(ddof=0),'reason':reason,'impact':'Metric interpretation only; features and historical coordinates unchanged'})
pd.DataFrame(cor).to_csv(R/'results/metric_correction_p1.csv',index=False)
