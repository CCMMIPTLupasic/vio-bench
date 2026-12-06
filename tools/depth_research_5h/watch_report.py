"""macOS kqueue completion hook: no periodic model polling or Codex invocations."""
import hashlib,json,os,select,subprocess,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-5h-20261204'
deadline=json.loads((D/'plan.json').read_text())['deadline_unix']
(D/'report-watcher.pid').write_text(str(os.getpid()))
names=('collection-ledger.json','resume-collection-ledger.json','completion-collection-ledger.json','learned-collection-ledger.json','learned_retry1-collection-ledger.json','learned_retry2-collection-ledger.json')
queue=select.kqueue();handles={};hashes={};dirty=True
def watch(path):
 fd=os.open(path,os.O_RDONLY);handles[str(path)]=fd
 queue.control([select.kevent(fd,filter=select.KQ_FILTER_VNODE,flags=select.KQ_EV_ADD|select.KQ_EV_CLEAR,fflags=select.KQ_NOTE_WRITE|select.KQ_NOTE_RENAME|select.KQ_NOTE_DELETE)],0,0)
watch(D)
try:
 while time.time()<deadline:
  changed=False
  for name in sorted(set(names)|{p.name for p in D.glob('*collection-ledger.json')}):
   path=D/name
   if not path.exists():continue
   if str(path) not in handles:watch(path)
   digest=hashlib.sha256(path.read_bytes()).hexdigest()
   if hashes.get(name)!=digest:hashes[name]=digest;changed=True
  if changed or dirty:
   dirty=False
   try:
    with (D/'report-callback.log').open('a') as log:
     subprocess.run([sys.executable,'-u',str(R/'tools/depth_research_5h/update_report.py')],cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=420)
   except Exception:(D/'report-watcher-last-error.txt').write_text(traceback.format_exc())
  # Kernel blocks until a completed-job ledger changes, or the user's deadline.
  queue.control(None,32,max(0,deadline-time.time()))
finally:
 queue.close()
 for fd in handles.values():os.close(fd)
