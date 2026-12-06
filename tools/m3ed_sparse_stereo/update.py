"""One event callback: analyze, extend sameHTML, draftKG, verify bibaboba copy."""
import fcntl,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/m3ed-sparse-stereo-20261205'
def run(args,**kw):
 args=list(map(str,args));network=args[0] in ('ssh','rsync')
 if network:kw['timeout']=min(kw.get('timeout',60),60)
 if args[0]=='rsync':args[1:1]=['--timeout=20','--partial','-z']
 if args[0]=='ssh':args[1:1]=['-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2']
 for attempt in range(3 if network else 1):
  try:return subprocess.run(args,cwd=R,check=True,**kw)
  except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
   if not network or attempt==2:raise
def main():
 with (D/'.report.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  from analyze import build
  a=build()
  if (D/'scale-diagnostic.json').exists():
   from scale_diagnostic import build as scale_build
   a['scale_diagnostic']=scale_build()
   (D/'analysis.json').write_text(json.dumps(a,indent=2))
  from plot import build as plot
  plot(a);sys.path.insert(0,str(R/'tools/baseline_suite'))
  from journal_transport import pack
  pack()
  from finish import render
  render(preview_limit=False)
  status=dict(updated_unix=time.time(),primary_done=len(a['runs']),fulls=len(a['runs']),smokes=a['smokes'],CPU=a['CPU'],errors=a['errors'])
  try:
   run([Path.home()/'.local/bin/kg-sync','--project','vio-bench'],capture_output=True,timeout=60)
   run(['/Users/higz/.local/share/uv/tools/kgraph/bin/python3',R/'tools/m3ed_sparse_stereo/record.py'],capture_output=True,timeout=60)
   lint=run([Path.home()/'.local/bin/kg','lint'],capture_output=True,text=True,timeout=60);status['kg_lint']=(lint.stdout+lint.stderr).strip()
   run([Path.home()/'.local/bin/kg-sync','--project','vio-bench'],capture_output=True,timeout=60)
  except Exception:status['kg_error']=traceback.format_exc()
  remote='/home/bibaboba/projects/vio-bench';transport='ssh -o ProxyCommand=none -o ConnectTimeout=12 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 -o IPQoS=none';ssh=['ssh','-o','ProxyCommand=none','-o','ConnectTimeout=12','bibaboba-vm']
  try:
   run(ssh+[f'mkdir -p {remote}/results/m3ed-sparse-stereo-20261205 {remote}/tools/m3ed_sparse_stereo'],capture_output=True,timeout=30)
   run(['rsync','-a','-e',transport,'--exclude','sparse-stereo-measurements.csv','--exclude','archives','--exclude','runtime','--exclude','.*','--exclude','__pycache__',str(D)+'/',f'bibaboba-vm:{remote}/results/m3ed-sparse-stereo-20261205/'],capture_output=True,timeout=180)
   run(['rsync','-a','-e',transport,'--exclude','__pycache__',str(R/'tools/m3ed_sparse_stereo')+'/',f'bibaboba-vm:{remote}/tools/m3ed_sparse_stereo/'],capture_output=True,timeout=60)
   run(ssh+[f'python3 {remote}/tools/m3ed_sparse_stereo/journal_transport.py --restore'],capture_output=True,timeout=60)
   report=R/'results/baseline-suite-20261127'
   run(['rsync','-a','-e',transport,report/'report.html',report/'topic-full.html',report/'summary.json',f'bibaboba-vm:{remote}/results/baseline-suite-20261127/'],capture_output=True,timeout=90)
   run(['rsync','-a','-e',transport,R/'tools/baseline_suite/finish.py',f'bibaboba-vm:{remote}/tools/baseline_suite/'],capture_output=True,timeout=30)
   paths=['results/baseline-suite-20261127/report.html','results/baseline-suite-20261127/topic-full.html','results/m3ed-sparse-stereo-20261205/analysis.json']
   checked=run(ssh+['sha256sum '+' '.join(remote+'/'+p for p in paths)],capture_output=True,text=True,timeout=30)
   actual={row.split()[1].removeprefix(remote+'/'):row.split()[0] for row in checked.stdout.splitlines()};expected={p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in paths};assert actual==expected
   status.update(bibaboba_verified=True,SHA256=expected)
  except Exception:status['delivery_error']=traceback.format_exc()
  (D/'report-status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
if __name__=='__main__':main()
