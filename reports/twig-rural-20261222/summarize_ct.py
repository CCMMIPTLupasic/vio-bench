from pathlib import Path
import numpy as np
import csv
rows=[]
for n in ('m3ed','summer','winter','rosario'):
    for config in ('repo','shift-0.5','shift+0.5'):
        base=None
        for mode in ('base','observe','apply'):
            if mode=='observe' and config!='repo':continue
            f=f'ct/{n}-{config}-{mode}'
            with open(f+'.csv')as stream:r=next(csv.DictReader(stream))
            z=np.load(f+'.npz');v=float(r['ape'])
            if base is None:base=v;ref=z['path']
            if mode=='observe':np.testing.assert_array_equal(z['path'],ref)
            r['pct']=100*(v/base-1)
            rows.append(dict(**r,**{k:z[k].tolist() if k in z else '' for k in ['applied','proposed','samples','updates','skipped','intercept_px','slope_px','next_px','mean_px','max_abs_px']}))
with open('transfer.csv','w')as stream:
    writer=csv.DictWriter(stream,rows[0]);writer.writeheader();writer.writerows(rows)
