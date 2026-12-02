from pathlib import Path
import numpy as np,pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from sklearn.metrics import silhouette_score
ROOT=Path(__file__).resolve().parents[1]; M=pd.read_csv(ROOT/'results/formal_metrics.csv'); Y=pd.read_csv('/data/adodas/SPromptGL-main/experiment/experiment83_9_2_tadpole_s02_fold2_cumulative_overlap/inputs/processed_standard_data.csv')['LABEL'].to_numpy(int)-1
FIG=ROOT/'results/figures'; FIG.mkdir(exist_ok=True); COL=['#4C9A91','#E6B15C','#D98282']; NAMES=['NC','MCI','AD']
# Formal records are seed 0, one record per model/fold/config.
F=M[M.seed==0].copy(); F.to_csv(ROOT/'results/formal_metrics_seed0.csv',index=False)
def stats(g,metrics):
 row={'model':g.model.iloc[0],'config':g.config.iloc[0],'n_folds':len(g)}
 for m in metrics: row[m+'_mean']=g[m].mean(); row[m+'_population_sd']=g[m].std(ddof=0)
 return row
metrics=['silhouette_2d','macro_silhouette','two_d_macro_within','two_d_macro_between','two_d_between_within_ratio','trustworthiness_actual_input_15','trustworthiness_actual_input_30','trustworthiness_raw_reference_15','trustworthiness_raw_reference_30','trustworthiness_standardized_reference_15','trustworthiness_standardized_reference_30','neighborhood_overlap_actual_input_15','neighborhood_overlap_actual_input_30','neighborhood_overlap_raw_reference_15','neighborhood_overlap_raw_reference_30','neighborhood_overlap_standardized_reference_15','neighborhood_overlap_standardized_reference_30','tsne_kl_divergence']
F.groupby(['model','config'],sort=False).apply(lambda g:pd.Series(stats(g,metrics)) ).reset_index(drop=True).to_csv(ROOT/'results/formal_summary.csv',index=False)
rows=[]
for cfg in F.config.unique():
 a=F[(F.config==cfg)&(F.model=='SPromptGL')].set_index('fold'); b=F[(F.config==cfg)&(F.model=='DReSP')].set_index('fold')
 for met in metrics:
  d=b[met]-a[met]; high_good=not any(k in met for k in ['within','kl_divergence'])
  wins=int((d>1e-12).sum()) if high_good else int((d< -1e-12).sum()); losses=int((d< -1e-12).sum()) if high_good else int((d>1e-12).sum())
  rows.append({'config':cfg,'metric':met,'dresp_minus_spromptgl_mean':d.mean(),'population_sd':d.std(ddof=0),'wins':wins,'ties':int((d.abs()<=1e-12).sum()),'losses':losses,'direction_better': 'higher' if high_good else 'lower'})
pd.DataFrame(rows).to_csv(ROOT/'results/paired_contrasts.csv',index=False)
# Seed stability of score and per-fold coordinate neighborhood agreement between seeds.
seedrows=[]
for (m,cfg,f),g in M[M.config.isin(['Z03','Z06'])].groupby(['model','config','fold']):
 coords={int(r.seed):np.load(r.coordinate_path) for r in g.itertuples()}
 for s in [0,1,2]:
  r=g[g.seed==s].iloc[0]; seedrows.append({'model':m,'config':cfg,'fold':f,'seed':s,'silhouette_2d':r.silhouette_2d,'trustworthiness15':r.trustworthiness_actual_input_15,'overlap15':r.neighborhood_overlap_actual_input_15,'coordinate_max_abs_vs_seed0':float(np.max(np.abs(coords[s]-coords[0]))),'coordinate_sha256':r.coordinate_sha256})
seed=pd.DataFrame(seedrows); seed.to_csv(ROOT/'results/seed_stability.csv',index=False)
# shared scatter primitive
def scatter(ax,c,title):
 for k in range(3): ax.scatter(c[Y==k,0],c[Y==k,1],s=7,alpha=.68,c=COL[k],edgecolors='none')
 ax.set_title(title,fontsize=9); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal',adjustable='datalim')
legend=[Line2D([0],[0],marker='o',linestyle='',color=COL[i],label=NAMES[i],markersize=6) for i in range(3)]
# ten fold figures
for f in range(1,11):
 fig,axs=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
 for ax,m,cfg in [(axs[0,0],'SPromptGL','Z06'),(axs[0,1],'DReSP','Z06'),(axs[1,0],'SPromptGL','Z03'),(axs[1,1],'DReSP','Z03')]:
  r=F[(F.fold==f)&(F.model==m)&(F.config==cfg)].iloc[0]; scatter(ax,np.load(r.coordinate_path),f'{m} {cfg} | Silhouette {r.silhouette_2d:.3f}')
 fig.legend(handles=legend,loc='outside lower center',ncol=3,frameon=False); fig.suptitle(f'TADPOLE Hidden40 | Fold {f:02d}'); fig.savefig(FIG/f'fold{f:02d}_Z03_Z06.png',dpi=600); plt.close(fig)
# parameter scan folds 1,6
for f in [1,6]:
 for cfg in F.config.unique():
  fig,axs=plt.subplots(1,2,figsize=(10,4.5),constrained_layout=True)
  for ax,m in zip(axs,['SPromptGL','DReSP']):
   r=F[(F.fold==f)&(F.model==m)&(F.config==cfg)].iloc[0]; scatter(ax,np.load(r.coordinate_path),f'{m} | {cfg} | S={r.silhouette_2d:.3f}')
  fig.legend(handles=legend,loc='outside lower center',ncol=3,frameon=False); fig.suptitle(f'Fold {f:02d} | {cfg}'); fig.savefig(FIG/f'fold{f:02d}_{cfg}_scan.png',dpi=300); plt.close(fig)
# PCA cumulative mean +/- population SD
pca=pd.read_csv(ROOT/'results/pca_explained_variance.csv'); fig,ax=plt.subplots(figsize=(8,5))
for m,sty in [('SPromptGL','-'),('DReSP','--')]:
 for space,color in [('Raw','#304B63'),('Standardized','#B85C38')]:
  q=pca[(pca.model==m)&(pca.space==space)].groupby('pc').explained_variance_ratio.agg(['mean',lambda x:x.std(ddof=0)]); cum=pca[(pca.model==m)&(pca.space==space)].pivot(index='fold',columns='pc',values='explained_variance_ratio').cumsum(axis=1); mu=cum.mean(); sd=cum.std(ddof=0); ax.plot(mu.index,mu.values,color=color,linestyle=sty,label=f'{m} {space}'); ax.fill_between(mu.index,mu.values-sd.values,mu.values+sd.values,color=color,alpha=.08)
ax.set(xlabel='Principal component',ylabel='Cumulative explained variance',xlim=(1,40),ylim=(0,1.01)); ax.legend(frameon=False,ncol=2,fontsize=8); fig.tight_layout(); fig.savefig(FIG/'pca_cumulative.png',dpi=300); plt.close(fig)
# Parameter sensitivity: silhouette and trustworthiness@15.
fig,axs=plt.subplots(1,2,figsize=(14,5),constrained_layout=True)
for ax,metric,title in [(axs[0],'silhouette_2d','2D Silhouette'),(axs[1],'trustworthiness_actual_input_15','Trustworthiness@15')]:
 for m,col in [('SPromptGL','#3B6C8E'),('DReSP','#C45B3C')]:
  q=F[F.model==m].groupby('config')[metric].agg(['mean',lambda x:x.std(ddof=0)]); configs=list(F.config.drop_duplicates()); q=q.reindex(configs); ax.errorbar(range(len(q)),q['mean'],yerr=q.iloc[:,1],marker='o',capsize=2,label=m,color=col)
 ax.set_xticks(range(14),F.config.drop_duplicates(),rotation=55); ax.set_title(title); ax.legend(frameon=False)
fig.savefig(FIG/'parameter_sensitivity.png',dpi=300); plt.close(fig)
# seed stability summary
fig,axs=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
for ax,metric,title in [(axs[0],'silhouette_2d','Silhouette by seed'),(axs[1],'trustworthiness15','Trustworthiness@15 by seed')]:
 for i,(m,col) in enumerate([('SPromptGL','#3B6C8E'),('DReSP','#C45B3C')]):
  for j,cfg in enumerate(['Z03','Z06']):
   q=seed[(seed.model==m)&(seed.config==cfg)].groupby('seed')[metric].agg(['mean',lambda x:x.std(ddof=0)]); ax.errorbar(q.index+(i*2+j)*.03,q['mean'],yerr=q.iloc[:,1],marker='o',capsize=3,color=col,linestyle=['-','--'][j],label=f'{m} {cfg}')
 ax.set_xticks([0,1,2]); ax.set_xlabel('t-SNE seed'); ax.set_title(title); ax.legend(frameon=False,fontsize=7)
fig.savefig(FIG/'seed_stability.png',dpi=300); plt.close(fig)
# Historical P1 correction: recreate old self-neighbor slicing and corrected exact-distance deterministic neighbor sets.
from sklearn.neighbors import NearestNeighbors
P1=Path('/model/spromptgl/experiment/experiment_dresp_tadpole_p1_three_stage_tsne'); old=[]; new=[]
for m in ['SPromptGL','DReSP']:
 for f in range(1,11):
  z=np.load(P1/f'results/features/{m}_fold{f:02d}.npz'); x=z['hidden'].astype(float); c=np.load(P1/f'results/coordinates/{m}_Classifier_Hidden_fold{f:02d}.npy').astype(float)
  a=NearestNeighbors(n_neighbors=16).fit(x).kneighbors(return_distance=False)[:,1:]; b=NearestNeighbors(n_neighbors=16).fit(c).kneighbors(return_distance=False)[:,1:]
  # Reconstruct erroneous P1 calculation: supplied no query so self-excluded, then removed true nearest.
  oldx=NearestNeighbors(n_neighbors=16).fit(x).kneighbors(return_distance=False)[:,1:]; oldc=NearestNeighbors(n_neighbors=16).fit(c).kneighbors(return_distance=False)[:,1:]
  old.append({'model':m,'fold':f,'old_overlap15':float(np.mean([len(set(i)&set(j))/15 for i,j in zip(oldx,oldc)]))})
  new.append({'model':m,'fold':f,'corrected_overlap15':float(np.mean([len(set(i)&set(j))/15 for i,j in zip(NearestNeighbors(n_neighbors=15).fit(x).kneighbors(return_distance=False),NearestNeighbors(n_neighbors=15).fit(c).kneighbors(return_distance=False))]))})
cor=[]
for m in ['SPromptGL','DReSP']:
 o=pd.DataFrame([r for r in old if r['model']==m]); n=pd.DataFrame([r for r in new if r['model']==m]); cor.append({'metric':'Hidden40 Neighborhood Overlap@15','model':m,'old_mean':o.old_overlap15.mean(),'old_population_sd':o.old_overlap15.std(ddof=0),'new_mean':n.corrected_overlap15.mean(),'new_population_sd':n.corrected_overlap15.std(ddof=0),'reason':'P1 removed second neighbor after sklearn had already excluded self; corrected k=15, euclidean deterministic neighbor sets','impact':'Hidden40 overlap@15; does not alter features, coordinates, silhouettes, or conclusions based on those metrics'})
pd.DataFrame(cor).to_csv(ROOT/'results/metric_correction.csv',index=False)
# Figure integrity manifest
manifest=[]
for p in sorted(FIG.glob('*.png')):
 im=Image.open(p); manifest.append({'path':str(p),'sha256':__import__('hashlib').sha256(p.read_bytes()).hexdigest(),'width':im.width,'height':im.height,'format':im.format})
pd.DataFrame(manifest).to_csv(ROOT/'results/figure_manifest.csv',index=False)
print('figures',len(manifest),'rows',len(M),'seed rows',len(seed))
