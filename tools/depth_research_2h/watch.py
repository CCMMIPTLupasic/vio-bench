"""kqueue on completed-job ledger; no periodic model monitoring."""
import hashlib,json,os,select,subprocess,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205';deadline=json.loads((D/'grant.json').read_text())['deadline_unix']
queue=select.kqueue();handles={};hashes={};dirty=True
(D/'watcher.pid').write_text(str(os.getpid()))
def watch(path):
 fd=os.open(path,os.O_RDONLY);handles[str(path)]=fd;queue.control([select.kevent(fd,filter=select.KQ_FILTER_VNODE,flags=select.KQ_EV_ADD|select.KQ_EV_CLEAR,fflags=select.KQ_NOTE_WRITE)],0,0)
watch(D)
try:
 while time.time()<deadline+120:
  changed=False
  for name in ('collection-ledger.json','stage-complete.json'):
   p=D/name
   if not p.exists():continue
   if str(p) not in handles:watch(p)
   sha=hashlib.sha256(p.read_bytes()).hexdigest()
   if hashes.get(name)!=sha:hashes[name]=sha;changed=True
  if dirty or changed:
   dirty=False
   try:
    with (D/'report-callback.log').open('a') as log:subprocess.run([sys.executable,'-u',str(R/'tools/depth_research_2h/update.py')],cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=420)
   except Exception:(D/'watcher-last-error.txt').write_text(traceback.format_exc())
  if (D/'stage-complete.json').exists():break
  queue.control(None,32,max(0,deadline+120-time.time()))
finally:
 queue.close()
 for fd in handles.values():os.close(fd)
