from pathlib import Path
import os,sys,subprocess
root=Path(__file__).parent.resolve()
obs=root/'observer'
def go(path,*args,matched=False,budget=False):
    env=dict(os.environ,PYTHONPATH=str(path),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    env.pop('MATCHED',None);env.pop('RECORDS',None)
    env.pop('BUDGET',None)
    if budget:env['BUDGET']='1'
    if matched:env['MATCHED']='1'
    subprocess.run([sys.executable,*args],cwd=path,env=env,check=True)
if __name__=='__main__':
    go(root,'launch.py','local','experiment_graph','try_direction')
    go(root,'summarize.py','direction_results')
    go(root,'-m','pytest','-q','check.py')
    go(root,'packet_local.py')
    go(obs,'transfer.py')
    go(obs,'transfer.py',matched=True)
    go(obs,'transfer.py',budget=True)
    go(obs,'klt_replay.py')
    go(obs,'probe.py')
    go(obs,'-m','pytest','-q','tools/native_joint/test_joint_packet.py','check_packet.py')
    go(root,'report.py')
