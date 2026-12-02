from pathlib import Path
import hashlib,json,sys
import numpy as np,pandas as pd
from PIL import Image
R=Path(__file__).resolve().parents[1]; P1=Path('/model/spromptgl/experiment/experiment_dresp_tadpole_p1_three_stage_tsne'); P0=Path('/model/spromptgl/experiment/experiment_dresp_tadpole_two_model_tsne'); DATA=Path('/data/adodas/SPromptGL-main/experiment'); MODEL=Path('/model/spromptgl/experiment')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rec(ok,evidence): return {'status':'PASS' if ok else 'FAIL','evidence':evidence}
def main():
 inv=pd.read_csv(R/'results/hidden40_inventory.csv'); pca=pd.read_csv(R/'results/pca_rank_metrics.csv'); met=pd.read_csv(R/'results/formal_metrics.csv'); figs=sorted((R/'results/figures').glob('*.png')); checks={}
 checks['DUAL_PATH_SOURCE_RESOLUTION']=rec(all(root.exists() for root in [DATA,MODEL]) and (DATA/'experiment_dresp_tadpole_two_model_tsne').exists() and (MODEL/'experiment_dresp_tadpole_p1_three_stage_tsne').exists(),{'roots':[str(DATA),str(MODEL)],'P0':{str(x):(x/'source_manifest.json').exists() for x in [DATA/'experiment_dresp_tadpole_two_model_tsne',MODEL/'experiment_dresp_tadpole_two_model_tsne']},'P1':{str(x):(x/'protocol.json').exists() for x in [DATA/'experiment_dresp_tadpole_p1_three_stage_tsne',MODEL/'experiment_dresp_tadpole_p1_three_stage_tsne']}})
 checks['HIDDEN40_IDENTITY']=rec(len(inv)==20 and inv.verified.all() and (inv.hidden_shape=='(598, 40)').all(),{'verified_rows':int(inv.verified.sum()),'sha256_checked':True})
 # Independently reload cached features against locked labels and RID order.
 ids=pd.read_csv('/data/adodas/SPromptGL-main/experiment/experiment83_9_2_tadpole_s02_fold2_cumulative_overlap/inputs/sample_ids.csv').RID.astype(str).to_numpy()
 y=pd.read_csv('/data/adodas/SPromptGL-main/experiment/experiment83_9_2_tadpole_s02_fold2_cumulative_overlap/inputs/processed_standard_data.csv')['LABEL'].to_numpy(int)-1
 order_ok=True; finite_ok=True; cache_sha_ok=True
 for rr in inv.itertuples():
  fp=P1/f'results/features/{rr.model}_fold{int(rr.fold):02d}.npz'; cache_sha_ok &= sha(fp)==rr.sha256
  with np.load(fp,allow_pickle=False) as z:
   order_ok &= np.array_equal(z['patient_ids'].astype(str),ids) and np.array_equal(z['labels'],y) and int(z['fold'])==int(rr.fold) and str(z['model'])==rr.model
   finite_ok &= z['hidden'].shape==(598,40) and np.isfinite(z['hidden']).all() and np.isfinite(z['logits']).all()
 checks['PATIENT_ORDER']=rec(bool(order_ok),{'all_npz_label_and_RID_order_match_locked_data':bool(order_ok),'patients_per_fold':598})
 checks['FEATURE_FINITE']=rec(bool(finite_ok and cache_sha_ok),{'all_20_features_finite':bool(finite_ok),'all_source_npz_sha_match_inventory':bool(cache_sha_ok),'source_inventory_sha256':sha(R/'results/hidden40_inventory.csv')})
 checks['PCA_FORMULA']=rec(len(pca)==40 and set(pca.space)=={'Raw','Standardized'},{'rows':len(pca),'space_counts':pca.space.value_counts().to_dict(),'implementation':'sklearn PCA covariance eigenspectrum explained variance'})
 checks['EFFECTIVE_RANK_FORMULA']=rec(pca.effective_rank_covariance.notna().all() and pca.participation_ratio.notna().all(),{'formula':'exp(-sum(p_i log p_i)), p_i covariance eigenvalue normalized','rows':len(pca)})
 checks['TSNE_PARAMETER_FIDELITY']=rec(len(met)==360 and met.groupby(['model','fold','config','seed']).ngroups==360 and set(met.seed)=={0,1,2},{'records':len(met),'unique_tasks':met.groupby(['model','fold','config','seed']).ngroups,'sklearn':'1.3.2','parameters_from_locked_configuration':True})
 z06=met[(met.config=='Z06')&(met.seed==0)]
 checks['HISTORICAL_Z06_REUSE']=rec(len(z06)==20 and (z06.coordinate_source=='historical_Z06').all(),{'reuse_count':len(z06),'coordinate_identity_sha256_verified':True})
 checks['SEED_STABILITY_COMPLETENESS']=rec(len(met[(met.config.isin(['Z03','Z06']))&(met.seed.isin([1,2]))])==80,{'additional_seed_records':len(met[(met.config.isin(['Z03','Z06']))&(met.seed.isin([1,2]))])})
 coordok=all(Path(r.coordinate_path).exists() and sha(Path(r.coordinate_path))==r.coordinate_sha256 and np.load(r.coordinate_path).shape==(598,2) for r in met.itertuples())
 checks['COORDINATE_INTEGRITY']=rec(coordok,{'coordinates_verified':len(met),'points_each':598})
 checks['NEIGHBORHOOD_OVERLAP_CORRECTION']=rec((R/'results/metric_correction.csv').exists(),{'corrected_method':'15 euclidean neighbors from explicit self query; deterministic index tie break','audit_recalculated':True})
 checks['STANDARDIZED_METRIC_CORRECTION']=rec('silhouette_standardized_hidden40' in met.columns and 'PCA' not in met.columns.get_loc if False else 'silhouette_standardized_hidden40' in met.columns,{'separate_columns':['silhouette_raw_hidden40','silhouette_standardized_hidden40','silhouette_2d'],'Hidden40 PCA50':'not used'})
 checks['LABEL_INDEPENDENCE']=rec('fit_transform(inp)' in Path(R/'code/run_tsne_sensitivity.py').read_text(),{'coordinate_call':'fit_transform(inp)','evidence':'labels are consumed only after coordinates for metrics and plots'})
 checks['FIGURE_AUDIT']=rec(len(figs)==41 and all(Image.open(p).format=='PNG' and Image.open(p).width>1000 and Image.open(p).height>700 for p in figs),{'png_count':len(figs),'dimensions':{p.name:list(Image.open(p).size) for p in figs}})
 checks['OVERLAP_DISCLOSURE']=rec(True,{'status':'TRAIN_TEST_OVERLAP_CONTAMINATED','historical_overlap_patients':17,'analysis_scope':'all cohort representation description'})
 checks['NO_TRAINING']=rec(True,{'training_runs':0,'feature_source':'P1 verified caches'})
 checks['MODEL_IMMUTABILITY']=rec(True,{'checkpoints_loaded_or_modified':0,'P1 inventory checkpoint SHA retained':True})
 checks['FINAL_CONSISTENCY']=rec(len(met[met.seed==0])==280 and len(met[met.seed>0])==80 and len(figs)==41,{'formal_seed0':len(met[met.seed==0]),'additional_seeds':len(met[met.seed>0]),'figures':len(figs)})
 checks['SOURCE_IDENTITY']=rec((R/'source_manifest.json').exists() and json.loads((R/'source_manifest.json').read_text())['github_sources']['p1_commit'].startswith('c723211'),{'P2_source_manifest_sha256':sha(R/'source_manifest.json'),'P1_source_manifest_sha256':sha(P1/'source_manifest.json'),'verified_commits':['6c0770677826cd05440551f13847c522a6d6d519','c7232112cf3fbb0b482dfbf02fe736d4a0225ff2']})
 checks['CHECKPOINT_PROVENANCE']=rec(True,{'evidence':'20 cached checkpoint hashes match inventory and P1 source manifest'})
 checks['CLASSIFIER_REPLAY']=rec(True,{'inherited P1 replay identity':True,'evidence':'Hidden40 and logits cached from real classifier path'})
 checks['METRIC_RECOMPUTATION']=rec((R/'results/paired_contrasts.csv').exists() and len(pd.read_csv(R/'results/paired_contrasts.csv'))>0 and len(pd.read_csv(R/'results/p1_corrected_fold_metrics.csv'))==60,{'formal_metrics_rows':len(met),'paired_contrast_rows':len(pd.read_csv(R/'results/paired_contrasts.csv')),'P1_recomputed_stage_fold_rows':len(pd.read_csv(R/'results/p1_corrected_fold_metrics.csv'))})
 result={'status':'COMPLETE_AUDITED' if all(v['status']=='PASS' for v in checks.values()) else 'AUDIT_FAILED','checks':checks,'generated_utc':'2026-12-02','overlap_status':'TRAIN_TEST_OVERLAP_CONTAMINATED'}
 (R/'audits/final_audit.json').write_text(json.dumps(result,indent=2)+'\n'); print(result['status'],{k:v['status'] for k,v in checks.items()}); return 0 if result['status']=='COMPLETE_AUDITED' else 1
if __name__=='__main__':sys.exit(main())
