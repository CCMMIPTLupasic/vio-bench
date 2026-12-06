"""Verified collection of corrected numerical-sensitivity attempts."""
import json,subprocess,sys
from listen import collect,D,R,SSH
child=subprocess.Popen(SSH+['tail -n +1 --follow=name --retry ~/vb/depth-research-2h-20261205/retry-events.jsonl'],stdout=subprocess.PIPE,text=True)
try:
 for line in child.stdout:
  e=json.loads(line)
  if e['type']=='job_finished':
   receipt=collect(e)
   with (D/'retry-collection-ledger.jsonl').open('a') as f:f.write(json.dumps(receipt)+'\n')
   print('RETRY_COLLECTED',e['policy'],e['mode'],flush=True)
   subprocess.run([sys.executable,'-u',str(R/'tools/depth_research_2h/update.py')],cwd=R,check=True,timeout=420)
  elif e['type']=='retry_finished':
   (D/'retry-complete.json').write_text(json.dumps(e,indent=2))
   subprocess.run([sys.executable,'-u',str(R/'tools/depth_research_2h/update.py')],cwd=R,check=True,timeout=420)
   print('RETRY_FINISHED',e,flush=True);break
finally:
 child.terminate()
 try:child.wait(timeout=10)
 except subprocess.TimeoutExpired:child.kill();child.wait()
