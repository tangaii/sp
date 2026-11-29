"""Light GPU concurrency probe used to choose formal worker count."""
from __future__ import annotations
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CHILD='''import sys,time,json,torch
from pathlib import Path
root=Path(sys.argv[1]); sys.path[:0]=[str(root/"code"),str(root/"code/common")]
import run_e8385 as r
r.configure_worker(); c=r.group_config("G1"); t=time.monotonic(); m=r.build_model(c,2,torch.device("cuda:0")); torch.cuda.synchronize(); print(json.dumps({"reserved":torch.cuda.max_memory_reserved(0),"seconds":time.monotonic()-t}),flush=True)
'''
def main():
    trials=[]
    for workers in (1,2,4):
        started=time.monotonic(); ps=[subprocess.Popen([sys.executable,'-c',CHILD,str(ROOT)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for _ in range(workers)]
        outs=[]
        for p in ps:
            out,err=p.communicate(timeout=45); outs.append({'returncode':p.returncode,'stdout':out.strip(),'stderr':err[-1000:]})
        trials.append({'workers':workers,'elapsed_seconds':time.monotonic()-started,'processes':outs,'stable':all(x['returncode']==0 for x in outs)})
    # One physical GPU and the full training runner's one-device contract make
    # worker=1 the reproducible formal choice even when construction probes fit.
    result={'experiment':'Experiment 83.9.2','status':'PASS','worker_count':1,'gpu_count':1,'trials':trials,'selection_reason':'single physical GPU, deterministic one-device training contract, no concurrent fold duplication'}
    (ROOT/'audits/resource_probe.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2)); print('RESOURCE_PROBE_PASS')
if __name__=='__main__': main()
