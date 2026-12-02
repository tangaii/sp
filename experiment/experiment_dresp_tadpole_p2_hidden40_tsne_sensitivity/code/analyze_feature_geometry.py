from pathlib import Path
import numpy as np, pandas as pd, hashlib, json
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score
ROOT=Path(__file__).resolve().parents[1]; P1=Path('/model/spromptgl/experiment/experiment_dresp_tadpole_p1_three_stage_tsne'); DATA=Path('/data/adodas/SPromptGL-main/experiment/experiment83_9_2_tadpole_s02_fold2_cumulative_overlap/inputs')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 y=np.loadtxt(DATA/'processed_standard_data.csv',delimiter=',',skiprows=1,usecols=365,dtype=int)-1
 ids=pd.read_csv(DATA/'sample_ids.csv').RID.astype(str).to_numpy(); rows=[]; ev=[]; inventory=[]
 for m in ['SPromptGL','DReSP']:
  for f in range(1,11):
   p=P1/f'results/features/{m}_fold{f:02}.npz'; z=np.load(p,allow_pickle=False); x=z['hidden'].astype(float)
   assert str(z['model'])==m and int(z['fold'])==f and x.shape==(598,40) and np.isfinite(x).all() and len(np.unique(z['patient_ids']))==598 and np.array_equal(z['patient_ids'].astype(str),ids) and np.array_equal(z['labels'],y)
   inventory.append({'model':m,'fold':f,'source':str(p),'sha256':sha(p),'checkpoint_sha256':str(z['checkpoint_sha256']),'hidden_shape':str(x.shape),'verified':True})
   for typ,a in [('Raw',x),('Standardized',StandardScaler().fit_transform(x))]:
    pc=PCA().fit(a); lam=pc.explained_variance_; prop=pc.explained_variance_ratio_; pr=(lam.sum()**2)/(lam@lam); er=np.exp(-np.sum((lam/lam.sum())*np.log(np.maximum(lam/lam.sum(),1e-300)))); sr=lam.max() and np.linalg.norm(a-a.mean(0),2)**2/np.sum((a-a.mean(0))**2)
    cumulative=np.cumsum(prop); pcs=pc.transform(a); corr=spearmanr(pcs[:,0],y).statistic
    row={'model':m,'fold':f,'space':typ,'pc1':prop[0],'pc1_pc2':cumulative[1],'pc1_pc3':cumulative[2],'pc1_pc5':cumulative[4],'pc1_pc10':cumulative[9],'dim90':int(np.searchsorted(cumulative,.9)+1),'dim95':int(np.searchsorted(cumulative,.95)+1),'dim99':int(np.searchsorted(cumulative,.99)+1),'effective_rank_covariance':er,'participation_ratio':pr,'stable_rank':sr,'near_zero_variance_dimensions':int((np.var(a,axis=0)<1e-12).sum()),'mean_abs_feature_correlation':float(np.mean(np.abs(np.corrcoef(a,rowvar=False)[np.triu_indices(40,1)]))),'pc1_spearman_abs':abs(corr)}
    for k,n in enumerate(['NC','MCI','AD']):
     q=pcs[y==k,0]; row[f'{n}_pc1_mean']=q.mean(); row[f'{n}_pc1_median']=np.median(q); row[f'{n}_pc1_sd']=q.std()
    rows.append(row)
    for j,v in enumerate(prop):ev.append({'model':m,'fold':f,'space':typ,'pc':j+1,'explained_variance_ratio':v})
 pd.DataFrame(inventory).to_csv(ROOT/'results/hidden40_inventory.csv',index=False); pd.DataFrame(rows).to_csv(ROOT/'results/pca_rank_metrics.csv',index=False); pd.DataFrame(ev).to_csv(ROOT/'results/pca_explained_variance.csv',index=False)
 pd.DataFrame(rows).groupby(['model','space']).mean(numeric_only=True).to_csv(ROOT/'results/pca_rank_summary.csv')
if __name__=='__main__':main()
