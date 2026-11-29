"""Create immutable pre-training source seals for Experiment 83.9.2."""
from __future__ import annotations
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code')); sys.path.insert(0,str(ROOT/'code/common'))
import run_e8385 as runner

def main():
    pre=ROOT/'audits/preflight.json'; resource=ROOT/'audits/resource_probe.json'
    p=json.loads(pre.read_text()); r=json.loads(resource.read_text())
    if p.get('status')!='PASS' or p.get('formal_training_allowed') is not True or r.get('status')!='PASS': raise RuntimeError('preflight/resource are not PASS')
    hashes=runner.current_implementation_hashes(); fingerprint=runner.implementation_fingerprint(hashes); records=[]
    for group in ('G1','G2','G3','G4'):
        seal={'experiment':'Experiment 83.9.2','status':'SEALED_BEFORE_TRAINING','group_scope':[group],
              'implementation_sha256':fingerprint,'files':hashes,'preflight_sha256':runner.sha_file(pre),
              'resource_probe_sha256':runner.sha_file(resource),'group_config_sha256':runner.sha_file(ROOT/'configs'/f'{group}.json'),
              'source_freeze':'No formal training source edits after this record'}
        path=ROOT/'audits'/f'training_seal_{group.lower()}.json'; path.write_text(json.dumps(seal,indent=2,sort_keys=True)+'\n')
        records.append({'group':group,'path':str(path),'implementation_sha256':fingerprint,'file_count':len(hashes)})
    freeze={'experiment':'Experiment 83.9.2','status':'SEALED','implementation_sha256':fingerprint,'groups':records,
            'source_hash_file_count':len(hashes),'sealed_at_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()}
    (ROOT/'audits/source_freeze.json').write_text(json.dumps(freeze,indent=2)+'\n')
    print(json.dumps(freeze,indent=2)); print('SOURCE_SEAL_PASS')
if __name__=='__main__': main()
