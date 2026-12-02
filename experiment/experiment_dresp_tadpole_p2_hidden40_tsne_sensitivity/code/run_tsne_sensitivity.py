from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
import numpy as np, pandas as pd, hashlib, json, time, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parents[1]; P1=Path('/model/spromptgl/experiment/experiment_dresp_tadpole_p1_three_stage_tsne'); P0=Path('/model/spromptgl/experiment/experiment_dresp_tadpole_two_model_tsne')
FEATURE=P1/'results/features'; COORD=ROOT/'results/coordinates'; COORD.mkdir(parents=True,exist_ok=True)
CONFIGS=[('R01','Raw',15,12,200),('R02','Raw',15,48,200),('R03','Raw',30,12,200),('R04','Raw',30,48,200),('R05','Raw',100,12,200),('R06','Raw',100,48,200),('Z01','Standardized',15,12,200),('Z02','Standardized',15,48,200),('Z03','Standardized',30,12,200),('Z04','Standardized',30,48,200),('Z05','Standardized',100,12,200),('Z06','Standardized',100,48,200),('L01','Standardized',30,12,100),('L02','Standardized',30,12,500)]
MODELS=['SPromptGL','DReSP']; COLORS={0:'#4C9A91',1:'#E6B15C',2:'#D98282'}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def neighbors(x,k):
 d=cdist(x,x,'sqeuclidean'); np.fill_diagonal(d,np.inf); ix=np.arange(len(x)); return np.array([np.lexsort((ix,row))[:k] for row in d])
def overlap(a,b): return float(np.mean([len(set(x).intersection(y))/a.shape[1] for x,y in zip(a,b)]))
def metrics(model,fold,cfg,prep,perp,ee,lr,seed,x,y,coords,kl,input_x,refs):
 out={'model':model,'fold':fold,'config':cfg,'preprocessing':prep,'perplexity':perp,'early_exaggeration':ee,'learning_rate':lr,'seed':seed,'coordinate_source':'historical_Z06' if cfg=='Z06' and seed==0 else 'new_unlabeled_tsne','tsne_kl_divergence':kl}
 out['silhouette_raw_hidden40']=silhouette_score(x,y); out['silhouette_standardized_hidden40']=silhouette_score(StandardScaler().fit_transform(x),y); out['silhouette_2d']=silhouette_score(coords,y); out['macro_silhouette']=out['silhouette_2d']
 within=[]; centers=[]
 for c in range(3):
  q=coords[y==c]; centers.append(q.mean(0)); within.append(np.linalg.norm(q-q.mean(0),axis=1).mean()); out[['nc','mci','ad'][c]+'_silhouette']=float(np.mean([])) if False else float(silhouette_score(coords,y,labels=None)) if False else float(np.mean(__import__('sklearn').metrics.silhouette_samples(coords,y)[y==c]))
 between=[np.linalg.norm(centers[a]-centers[b]) for a,b in [(0,1),(0,2),(1,2)]]
 out.update(two_d_macro_within=float(np.mean(within)),two_d_macro_between=float(np.mean(between)),two_d_between_within_ratio=float(np.mean(between)/np.mean(within)))
 for name,xx in [('nc',0),('mci',1),('ad',2)]:
  q=x[y==xx]; out[name+'_within_distance']=float(np.linalg.norm(q-q.mean(0),axis=1).mean())
 centersx=[x[y==c].mean(0) for c in range(3)]
 for n,(a,b) in zip(['nc_mci','nc_ad','mci_ad'],[(0,1),(0,2),(1,2)]): out[n+'_distance']=float(np.linalg.norm(centersx[a]-centersx[b]))
 out['macro_between_within_ratio']=float(np.mean([np.linalg.norm(centersx[a]-centersx[b]) for a,b in [(0,1),(0,2),(1,2)]])/np.mean([np.linalg.norm(x[y==c]-centersx[c],axis=1).mean() for c in range(3)]))
 for label,ref in refs.items():
  for k in (15,30):
   out[f'trustworthiness_{label}_{k}']=trustworthiness(ref,coords,n_neighbors=k)
   out[f'neighborhood_overlap_{label}_{k}']=overlap(neighbors(ref,k),neighbors(coords,k))
 return out
def task(t):
 model,fold,cfg,pre,perp,ee,lr,seed,y=t
 p=FEATURE/f'{model}_fold{fold:02d}.npz'
 with np.load(p,allow_pickle=False) as z:x=z['hidden'].astype('float64'); ident=sha(p)
 raw=x; std=StandardScaler().fit_transform(x); inp=raw if pre=='Raw' else std
 if cfg=='Z06' and seed==0:
  cp=P1/f'results/coordinates/{model}_Classifier_Hidden_fold{fold:02d}.npy'
  c=np.load(cp).astype('float32'); kl=np.nan; source=cp
 else:
  key=f'{model}_F{fold:02}_{cfg}_S{seed}_{ident[:12]}_sklearn132.npy'; cp=COORD/key
  meta=cp.with_suffix('.json')
  if cp.exists() and meta.exists() and json.loads(meta.read_text()).get('feature_sha256')==ident: c=np.load(cp); kl=float(json.loads(meta.read_text())['kl'])
  else:
   model_tsne=TSNE(n_components=2,perplexity=perp,early_exaggeration=ee,learning_rate=lr,metric='euclidean',init='pca',random_state=seed,n_iter=3000,verbose=0)
   c=model_tsne.fit_transform(inp).astype('float32'); kl=float(model_tsne.kl_divergence_); np.save(cp,c); meta.write_text(json.dumps({'feature_sha256':ident,'kl':kl,'model':model,'fold':fold,'config':cfg,'seed':seed,'input_sha256':hashlib.sha256(np.ascontiguousarray(inp).view(np.uint8)).hexdigest(),'sklearn':'1.3.2'}))
 refs={'actual_input':inp,'raw_reference':raw,'standardized_reference':std}
 row=metrics(model,fold,cfg,pre,perp,ee,lr,seed,raw,y,c,kl,inp,refs); row.update(feature_sha256=ident,coordinate_path=str(cp),coordinate_sha256=sha(cp),n_points=len(c),coordinate_source_path=str(source) if cfg=='Z06' and seed==0 else str(cp))
 return row

def main(workers=6):
 y=pd.read_csv('/data/adodas/SPromptGL-main/experiment/experiment83_9_2_tadpole_s02_fold2_cumulative_overlap/inputs/processed_standard_data.csv')['LABEL'].to_numpy(int)-1
 tasks=[]
 for m in MODELS:
  for f in range(1,11):
   for cfg,pre,p,e,l in CONFIGS: tasks.append((m,f,cfg,pre,p,e,l,0,y))
   for cfg in ['Z03','Z06']:
    _,pre,p,e,l=next(q for q in CONFIGS if q[0]==cfg)
    for s in [1,2]:tasks.append((m,f,cfg,pre,p,e,l,s,y))
 # preserve resumability by accepting only rows that point to present identity-valid coordinates
 outfile=ROOT/'results/formal_metrics.csv'; done={}
 if outfile.exists():
  for _,r in pd.read_csv(outfile).iterrows():
   cp=Path(r.coordinate_path)
   if cp.exists() and sha(cp)==r.coordinate_sha256: done[(r.model,int(r.fold),r.config,int(r.seed))]=r.to_dict()
 pending=[t for t in tasks if (t[0],t[1],t[2],t[7]) not in done]
 print(f'workers={workers} cpu={os.cpu_count()} tasks={len(tasks)} done={len(done)} pending={len(pending)}',flush=True)
 rows=list(done.values()); t0=time.time()
 with ProcessPoolExecutor(max_workers=workers) as pool:
  futs={pool.submit(task,t):t for t in pending}
  for i,fu in enumerate(as_completed(futs),1):
   r=fu.result(); rows.append(r)
   pd.DataFrame(rows).to_csv(outfile,index=False)
   if i%10==0: print(f'completed {i}/{len(pending)} elapsed={time.time()-t0:.1f}s',flush=True)
 print('TOTAL',len(rows),flush=True)
if __name__=='__main__': main()
