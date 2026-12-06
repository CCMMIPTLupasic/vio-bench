"""Completion event -> collect, KG, existing topic report. No model loop."""
import fcntl,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'results/depth-scale-trials-20261203'
sys.path[:0]=[str(ROOT/'tools/baseline_suite'),str(ROOT/'tools/frame_runtime')]
import finish,deliver
from runtime_transfer import collect
from trial_results import record

def publish():
    with (finish.OUT/'publication.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);finish.render();finish.publish()
        deliver.PROXY='none';deliver.deliver()
        subprocess.run(['rsync','-az','--exclude=.*','--timeout=60','-e','ssh -o ConnectTimeout=15 -o ProxyCommand=none',str(D)+'/',f'bibaboba-vm:/home/bibaboba/projects/vio-bench/results/{D.name}/'],check=True,timeout=240)

def main():
    deadline=time.time()+4*3600
    while True:
        try:finish.wait('depth-scale-trials-20261203','series.pid');break
        except Exception:
            if time.time()>deadline:raise
            time.sleep(30)
    collect('','depth-scale-trials-20261203',D/'transfer')
    shutil.copytree(D/'transfer/depth-scale-trials-20261203',D/'gpu',dirs_exist_ok=True)
    subprocess.run([str(Path.home()/'.local/bin/kg-sync'),'--project','vio-bench'],check=True)
    record();subprocess.run(['kg','lint'],check=True,cwd=ROOT)
    subprocess.run([str(Path.home()/'.local/bin/kg-sync'),'--project','vio-bench'],check=True)
    publish();(D/'callback-status.json').write_text(json.dumps(dict(status='collected and published',model_polling=False)))

if __name__=='__main__':
    try:main()
    except Exception:
        (D/'callback-error.txt').write_text(traceback.format_exc())
        (D/'callback-status.json').write_text(json.dumps(dict(status='collection failed; server results retained',model_polling=False)))
        raise
