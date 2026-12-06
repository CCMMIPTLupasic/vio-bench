"""Bounded serial GPU queue; deterministic completion, no LLM polling."""
import fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;deadline=time.time()+3*3600
assert not (H/'stage.json').exists(),'Preserve prior stage'
(H/'stage.json').write_text(json.dumps(dict(deadline_unix=deadline,authorization='03Dec explicit user try depth/scale methods; existingGPU,serial,no paidresources',model_polling=False)))
(H/'series.pid').write_text(str(os.getpid()));ledger=[]
for key in ('terrasentia','m3ed','rosario','park','garden'):
    for variant in ('drop','all','late'):
        for mode in ('smoke','full'):
            row=dict(case=key,variant=variant,mode=mode)
            if (H/'STOP').exists() or time.time()>=deadline:break
            (H/'state.json').write_text(json.dumps(dict(status='waiting for free GPU',**row)))
            with (Path.home()/'vb/.gpu-estimator.lock').open('a') as lock:
                while True:
                    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                    except BlockingIOError:
                        if time.time()>=deadline:break
                        time.sleep(10)
                while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
                    if time.time()>=deadline or (H/'STOP').exists():break
                    time.sleep(20)
                if time.time()>=deadline or (H/'STOP').exists():break
                (H/'state.json').write_text(json.dumps(dict(status='running',**row)))
                with (H/(key+'-'+variant+'-'+mode+'.log')).open('w') as log:
                    proc=subprocess.Popen([sys.executable,'-u',str(H/'job.py'),key,variant,mode],cwd=H,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try:rc=proc.wait(timeout=min(3300 if mode=='full' else 900,max(1,deadline-time.time())))
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait();rc=124
            row.update(exit_code=rc,result_exists=(H/'jobs'/key/variant/mode/'result.json').exists());ledger.append(row)
            (H/'ledger.json').write_text(json.dumps(ledger,indent=2))
            if rc or not row['result_exists']:break
(H/'COMPLETE.json').write_text(json.dumps(dict(status='deadline' if time.time()>=deadline else 'done',jobs=len(ledger),failures=sum(bool(r['exit_code']) for r in ledger))))
(H/'state.json').write_text((H/'COMPLETE.json').read_text())
