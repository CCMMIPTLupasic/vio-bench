import os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
root=Path(__file__).parent.resolve()
splits=['first','second','test','confirm']
def launch(task):
    split,script=task
    with open(root/split/(script+'.log'),'w')as f:
        subprocess.run([sys.executable,str(root/(script+'.py'))],cwd=root/split,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(split,script,flush=True)
def batch(scripts):
    with ThreadPoolExecutor(max_workers=2)as pool:
        list(pool.map(launch,[(split,script)for script in scripts for split in splits]))
if __name__=='__main__':batch(sys.argv[1:] or ['shared'])
