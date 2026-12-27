import time,subprocess,sys
from pathlib import Path
start=time.time()
while not Path('check-city.csv').is_file():
    time.sleep(20)
    if time.time()-start>3*3600:raise SystemExit(1)
for script,args in [('bounded',['city']),('extended',['city']),('release_test',['city']),('cold',['city']),('local_eval',[])]:
    subprocess.run([sys.executable,'-B',script+'.py',*args],check=True)
