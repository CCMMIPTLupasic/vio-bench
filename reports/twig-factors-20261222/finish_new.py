from pathlib import Path
import time,subprocess,sys
def execute(*args):subprocess.run([sys.executable,*args],check=True)
if __name__=='__main__':
    for i in range(480):
        if Path('external/frames/sand2/unlabeled.json').exists() and not Path('blind.csv').exists():execute('no_reference.py')
        if all(Path(f'held/{n}.csv').exists()for n in ('easy2','plaza','road1'))and Path('blind.csv').exists():
            import csv
            rows=[]
            for n in ('easy2','road1','plaza'):
                with open('held/'+n+'.csv')as f:rows.extend(csv.DictReader(f))
            with open('held.csv','w')as f:
                w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
            for s in ('reproduce','evidence','decompose'):execute(s+'.py')
            break
        time.sleep(20)
