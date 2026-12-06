"""Per-job completion stream -> verified local archive, no model polling."""
import hashlib,json,os,subprocess,tarfile,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'results/depth-research-5h-20261204'
REMOTE='vb/depth-research-5h-20261204'
SSH=['ssh','-o','ConnectTimeout=12','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=6','gpu']

def collect(event):
    case,policy,mode=[event[k] for k in ('case','policy','mode')]
    assert case in ('m3ed','terrasentia','rosario','park','garden')
    assert all(c.isalnum() or c in '_-' for c in policy+mode)
    code='''from pathlib import Path
import sys,tarfile
h=Path.home()/REMOTE;p=h/'jobs'/CASE/POLICY
paths=[p/MODE,p/'entry.py',p/'temporal_depth_birth_only.py',p/'setup.json',p/'case.json',h/(CASE+'-'+POLICY+'-'+MODE+'.log')]
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tar:
 for root in paths:
  for f in (root.rglob('*') if root.is_dir() else [root]):
   if f.is_file() and not f.is_symlink() and f.suffix in ('.json','.jsonl','.txt','.log','.csv','.npz','.py'):
    tar.add(f,arcname=str(f.relative_to(h)),recursive=False)
'''
    for k,v in dict(REMOTE=REMOTE,CASE=case,POLICY=policy,MODE=mode).items():code=code.replace(k,repr(v))
    archives=D/'archives';archives.mkdir(exist_ok=True)
    path=archives/(case+'-'+policy+'-'+mode+'.tar.gz')
    with path.open('wb') as out:subprocess.run(SSH+['python3 -'],input=code.encode(),stdout=out,check=True,timeout=180)
    target=D/'gpu';target.mkdir(exist_ok=True)
    with tarfile.open(path) as tar:tar.extractall(target,filter='data')
    result=target/'jobs'/case/policy/mode/'result.json'
    if event.get('result_exists'):
        assert hashlib.sha256(result.read_bytes()).hexdigest()==event['result_sha256']
    return dict(case=case,policy=policy,mode=mode,archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),result_exists=result.exists())

def main():
    event_file=os.environ.get('VIO_EVENT_FILE','events.jsonl')
    assert event_file in ('events.jsonl','events_resume.jsonl','events_completion.jsonl','events_admission.jsonl')
    ledger_path=D/({'events.jsonl':'collection-ledger.json','events_resume.jsonl':'resume-collection-ledger.json','events_completion.jsonl':'completion-collection-ledger.json','events_admission.jsonl':'admission-collection-ledger.json'}[event_file]);ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    done={(x['case'],x['policy'],x['mode']) for x in ledger};deadline=json.loads((D/'plan.json').read_text())['deadline_unix']+900
    while time.time()<deadline:
        event_file=os.environ.get('VIO_EVENT_FILE','events.jsonl')
        assert event_file in ('events.jsonl','events_resume.jsonl','events_completion.jsonl','events_admission.jsonl')
        child=subprocess.Popen(SSH+['tail -n +1 --follow=name --retry ~/vb/depth-research-5h-20261204/'+event_file],stdout=subprocess.PIPE,text=True)
        try:
            for line in child.stdout:
                try:e=json.loads(line)
                except json.JSONDecodeError:continue
                if e['type']=='stage_finished':
                    (D/(event_file+'-complete.json')).write_text(json.dumps(e,indent=2));print('STAGE_FINISHED',e,flush=True);return
                if e['type']!='job_finished':continue
                key=(e['case'],e['policy'],e['mode'])
                if key in done:continue
                receipt=None
                for retry in range(3):
                    try:receipt=collect(e);break
                    except Exception:
                        (D/'collector-last-error.txt').write_text(traceback.format_exc())
                        if retry<2:time.sleep(10)
                if receipt is None:raise RuntimeError('Three collection retries failed; remote artifacts remain in ClearML')
                ledger.append(receipt);done.add(key);ledger_path.write_text(json.dumps(ledger,indent=2));print('COLLECTED',key,flush=True)
        finally:
            child.terminate()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        time.sleep(10)
    raise TimeoutError('Completion stream deadline')

if __name__=='__main__':
    try:main()
    except Exception:(D/'collector-error.txt').write_text(traceback.format_exc());raise
