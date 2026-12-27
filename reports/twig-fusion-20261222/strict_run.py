from holdout import *
import time
for n in GT+TEST:
    for _ in range(240):
        if Path('strict/'+n+'.npz').exists():break
        time.sleep(2)
    a=load(n) if n in GT else cached(n)
    for k in ['range_equal','mask_equal']:
        if not Path('runs/'+n+'-'+k+'.csv').exists():run(n,k,a)
