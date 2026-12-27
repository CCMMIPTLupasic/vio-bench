from analyze import *
from robustness import SEEDS
def aggregate():
    main=matrix();seed=matrix('seeds');ctrl=matrix('controls')
    rows=[]
    for n in ROUTES:
        s=np.array([float(seed[n,'both'+str(k)]['pct']) for k in SEEDS])
        v=np.array([float(seed[n,'visual'+str(k)]['pct']) for k in SEEDS])
        c=[float(ctrl[n,'shift'+str(k)]['pct']) for k in range(1,11)]
        pct=float(main[n,'split']['pct'])
        r=next(r for r in read('repeatability') if r['route']==n and r['channel']=='KLT_T')
        rows.append(dict(route=n,strict=main[n,'strict']['ape'],split=main[n,'split']['ape'],pct=pct,
         first_visual=main[n,'vision']['pct'],first_imu=main[n,'imu']['pct'],min=s.min(),median=np.median(s),max=s.max(),mean=s.mean(),wins=int((s<0).sum()),
         vis_mean=v.mean(),vis_wins=int((v<0).sum()),better_than_visual=int((s<v).sum()),
         shift_wins=int(np.sum(pct<np.array(c))),coverage=int(r['both'])/int(r['packets'])))
    return rows
if __name__=='__main__':
    rows=aggregate()
    save('comparison.csv',rows)
    for r in rows:print(r['route'],np.round([r[k] for k in list(rows[0])[6:]],3))
    for k in ('mean','vis_mean','wins','vis_wins','better_than_visual','shift_wins'):print(k,np.sum([r[k] for r in rows]),np.mean([r[k] for r in rows]))
