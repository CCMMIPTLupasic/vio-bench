"""Completed-job callback: validate, extend report, update KG, deliver to bibaboba.

Paperclip deliberately omitted by the user's latest instruction.
"""
import fcntl,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-5h-20261204'
env=dict(os.environ,MPLCONFIGDIR='/tmp/vio-depth5h-mpl',XDG_CACHE_HOME='/tmp/vio-depth5h-cache')
def run(args,**kw):return subprocess.run(list(map(str,args)),check=True,cwd=R,env=env,**kw)
def main():
 with (D/'.report.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  from analyze import build
  a=build();sys.path.insert(0,str(R/'tools/baseline_suite'))
  from finish import render
  render(preview_limit=False)
  status=dict(updated_unix=time.time(),current_full=a['current_full'],smokes=a['smokes'],learned=len(a['learned']),Paperclip='explicitly excluded by user')
  try:
   run([Path.home()/'.local/bin/kg-sync','--project','vio-bench'],capture_output=True,timeout=60)
   run(['/Users/higz/.local/share/uv/tools/kgraph/bin/python3',R/'tools/depth_research_5h/record_results.py'],capture_output=True,timeout=60)
   lint=run([Path.home()/'.local/bin/kg','lint'],capture_output=True,text=True,timeout=60)
   status['kg_lint']=(lint.stdout+lint.stderr).strip()
   run([Path.home()/'.local/bin/kg-sync','--project','vio-bench'],capture_output=True,timeout=60)
  except Exception:status['kg_error']=traceback.format_exc()
  ssh=['ssh','-o','ProxyCommand=none','-o','ConnectTimeout=12','bibaboba-vm']
  remote='/home/bibaboba/projects/vio-bench'
  try:
   run(ssh+[f'mkdir -p {remote}/results/depth-research-5h-20261204 {remote}/tools/depth_research_5h'],capture_output=True,timeout=30)
   transport='ssh -o ProxyCommand=none -o ConnectTimeout=12'
   run(['rsync','-a','-e',transport,'--exclude','archives','--exclude','__pycache__','--exclude','.*',str(D)+'/',f'bibaboba-vm:{remote}/results/depth-research-5h-20261204/'],capture_output=True,timeout=240)
   run(['rsync','-a','-e',transport,'--exclude','__pycache__',str(R/'tools/depth_research_5h')+'/',f'bibaboba-vm:{remote}/tools/depth_research_5h/'],capture_output=True,timeout=60)
   report=R/'results/baseline-suite-20261127'
   run(['rsync','-a','-e',transport,report/'report.html',report/'topic-full.html',report/'summary.json',f'bibaboba-vm:{remote}/results/baseline-suite-20261127/'],capture_output=True,timeout=90)
   files=['results/baseline-suite-20261127/report.html','results/baseline-suite-20261127/topic-full.html','results/depth-research-5h-20261204/analysis.json','results/depth-research-5h-20261204/live-independent-check.json']
   check=run(ssh+['sha256sum '+' '.join(remote+'/'+f for f in files)],capture_output=True,text=True,timeout=30)
   received={line.split()[1].removeprefix(remote+'/'):line.split()[0] for line in check.stdout.splitlines()}
   expected={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in files};assert received==expected
   status.update(bibaboba_verified=True,SHA256=expected)
  except Exception:status['delivery_error']=traceback.format_exc()
  (D/'report-callback-status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
if __name__=='__main__':main()
