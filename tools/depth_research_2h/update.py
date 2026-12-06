"""One completion callback: same report, draftKG, verified bibaboba copy."""
import fcntl,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205'
env=dict(os.environ,MPLCONFIGDIR='/tmp/vio-depth2h-mpl',XDG_CACHE_HOME='/tmp/vio-depth2h-cache')
def run(args,**kw):return subprocess.run(list(map(str,args)),check=True,cwd=R,env=env,**kw)
def main():
 with (D/'.report.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  sys.path.insert(0,str(R/'tools/depth_research_5h'))
  from analyze import build as overall
  overall()
  from analyze_stage import build
  a=build()
  from validate_stage import build as validate
  checks=validate()
  from plot_routes import build as plot
  plot()
  from birth_coverage import build as coverage
  coverage()
  sys.path.insert(0,str(R/'tools/baseline_suite'))
  from finish import render
  render(preview_limit=False)
  status=dict(updated_unix=time.time(),primary_done=a['primary_completed'],new_full=len(a['full_results']),independently_checked_fulls=checks['checked_fulls'],smokes=a['smokes'],Terra_paired_initializations=len(a['sensitivity']),deadline_UTC=a['grant']['deadline_UTC'])
  try:
   run([Path.home()/'.local/bin/kg-sync','--project','vio-bench'],capture_output=True,timeout=60)
   command=['/Users/higz/.local/share/uv/tools/kgraph/bin/python3',R/'tools/depth_research_2h/record_stage.py']
   if a['source_stage_complete']:command+=['--finalize']
   run(command,capture_output=True,timeout=60)
   lint=run([Path.home()/'.local/bin/kg','lint'],capture_output=True,text=True,timeout=60);status['kg_lint']=(lint.stdout+lint.stderr).strip()
   run([Path.home()/'.local/bin/kg-sync','--project','vio-bench'],capture_output=True,timeout=60)
  except Exception:status['kg_error']=traceback.format_exc()
  remote='/home/bibaboba/projects/vio-bench';ssh=['ssh','-o','ProxyCommand=none','-o','ConnectTimeout=12','bibaboba-vm'];transport='ssh -o ProxyCommand=none -o ConnectTimeout=12'
  try:
   run(ssh+[f'mkdir -p {remote}/results/depth-research-2h-20261205 {remote}/tools/depth_research_2h'],capture_output=True,timeout=30)
   run(['rsync','-a','-e',transport,'--exclude','archives','--exclude','__pycache__','--exclude','runtime','--exclude','.*',str(D)+'/',f'bibaboba-vm:{remote}/results/depth-research-2h-20261205/'],capture_output=True,timeout=180)
   run(['rsync','-a','-e',transport,'--exclude','__pycache__',str(R/'tools/depth_research_2h')+'/',f'bibaboba-vm:{remote}/tools/depth_research_2h/'],capture_output=True,timeout=60)
   old=R/'results/baseline-suite-20261127'
   run(['rsync','-a','-e',transport,old/'report.html',old/'topic-full.html',old/'summary.json',f'bibaboba-vm:{remote}/results/baseline-suite-20261127/'],capture_output=True,timeout=90)
   run(['rsync','-a','-e',transport,R/'results/depth-research-5h-20261204/analysis.json',f'bibaboba-vm:{remote}/results/depth-research-5h-20261204/'],capture_output=True,timeout=60)
   paths=['results/baseline-suite-20261127/report.html','results/baseline-suite-20261127/topic-full.html','results/depth-research-2h-20261205/analysis.json']
   checked=run(ssh+['sha256sum '+' '.join(remote+'/'+p for p in paths)],capture_output=True,text=True,timeout=30)
   actual={r.split()[1].removeprefix(remote+'/'):r.split()[0] for r in checked.stdout.splitlines()};expected={p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in paths};assert actual==expected
   status.update(bibaboba_verified=True,SHA256=expected)
  except Exception:status['delivery_error']=traceback.format_exc()
  (D/'report-status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
if __name__=='__main__':main()
