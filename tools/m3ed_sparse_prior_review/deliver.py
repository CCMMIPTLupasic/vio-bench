"""Publish the same topic report and verify actual remote bytes."""
import hashlib,json,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/m3ed-sparse-prior-review-20261205'
SSH=['ssh','-o','ProxyCommand=none','-o','ConnectTimeout=12','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2','-o','IPQoS=none','bibaboba-vm']
TRANSPORT='ssh -o ProxyCommand=none -o ConnectTimeout=12 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 -o IPQoS=none'
REMOTE='/home/bibaboba/projects/vio-bench'


def run(args):
 for attempt in range(3):
  try:return subprocess.run(list(map(str,args)),cwd=R,capture_output=True,text=True,check=True,timeout=60)
  except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:
   with (D/'delivery-errors.jsonl').open('a') as log:log.write(json.dumps(dict(time_unix=time.time(),attempt=attempt,error=str(error),stderr=str(getattr(error,'stderr',''))[-4000:]))+'\n')
   if attempt==2:raise


def copy(paths,target):return run(['rsync','--timeout=20','--partial','-az','-e',TRANSPORT,*paths,f'bibaboba-vm:{REMOTE}/{target}'])


if __name__=='__main__':
 preview=json.loads((D/'preview.json').read_text());assert not preview['errors'] and preview['metricTextMatchesSource']
 lint=run([Path.home()/'.local/bin/kg','lint']);lint_text=(lint.stdout+lint.stderr).strip()
 run(SSH+['mkdir -p '+REMOTE+'/tools/m3ed_sparse_prior_review '+REMOTE+'/results/m3ed-sparse-prior-review-20261205'])
 copy([str(R/'tools/m3ed_sparse_prior_review')+'/'],'tools/m3ed_sparse_prior_review/')
 copy([str(D)+'/'],'results/m3ed-sparse-prior-review-20261205/')
 copy([R/'tools/baseline_suite/finish.py'],'tools/baseline_suite/')
 base=R/'results/baseline-suite-20261127';copy([base/n for n in ('report.html','topic-full.html','summary.json')],'results/baseline-suite-20261127/')
 paths=['results/baseline-suite-20261127/report.html','results/baseline-suite-20261127/topic-full.html','results/m3ed-sparse-prior-review-20261205/evidence.json']
 expected={p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in paths}
 checked=run(SSH+['sha256sum '+' '.join(REMOTE+'/'+p for p in paths)])
 actual={row.split()[1].removeprefix(REMOTE+'/'):row.split()[0] for row in checked.stdout.splitlines()};assert actual==expected
 registry=Path.home()/'.codex/exp-reports/registry.md';lines=registry.read_text().splitlines();hits=[i for i,line in enumerate(lines) if line.startswith('| vio-bench-online-baselines |')];assert len(hits)==1
 lines[hits[0]]=f'| vio-bench-online-baselines | {R} | results/baseline-suite-20261127/report.html; bibaboba samepath; Paperclip excluded | 2026-12-05 | M3ED sparse stereo/track priors review, proposed architecture; archived11fulls preserved; no new experiments. |'
 registry.write_text('\n'.join(lines)+'\n')
 result=dict(completed_unix=time.time(),status='complete',scope='Existing evidence and source audit; proposed architecture, not implemented or queued',new_estimator_runs=0,new_GPU_workloads=0,bibaboba_verified=True,SHA256=expected,KG=lint_text,preview=preview,review='draft')
 (D/'FINAL.json').write_text(json.dumps(result,indent=2));copy([D/'FINAL.json'],'results/m3ed-sparse-prior-review-20261205/')
 print(json.dumps(result,ensure_ascii=False))
