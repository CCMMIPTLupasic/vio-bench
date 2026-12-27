from pathlib import Path
import numpy as np
import csv
d=Path(__file__).parent
x=np.genfromtxt(d.parent.parent/'usage/fresh.csv',delimiter=',',names=True)
q=1-x['risk']
with (d/'signals.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['lo','hi','n','gt_error_gt_2px','gt_error_gt_5px','median_px'])
    for a,b in [(0,.5),(.5,.75),(.75,.85),(.85,.90),(.9,.95),(.95,.99),(.99,1.01)]:
        e=x['error'][(q>=a)&(q<b)]
        w.writerow([a,min(b,1),len(e),np.mean(e>2),np.mean(e>5),np.median(e)])
