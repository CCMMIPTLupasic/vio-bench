from evaluate import *
from controls import run_control
from diagnose import diagnose
from alternative import alternative
import csv,time
def collect(wait=False):
    controls=[];extra=[];diag=[];allrows=[]
    for n in clips:
        path=Path('result-'+n+'.csv')
        while wait and not path.exists():time.sleep(2)
        with open(path)as f:allrows+=list(csv.DictReader(f))
        controls+=run_control(n)
        extra+=alternative(n)
        diag+=diagnose(n)
        save('controls',controls);save('alternative',extra);save('diagnose',diag);save('results',allrows)
if __name__=='__main__':collect('--wait' in sys.argv)
