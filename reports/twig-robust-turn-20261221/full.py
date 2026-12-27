from confirm import *
from prior import value
from shared import Shared
def configs():
    k=value()
    return [('gauss',Model('gauss',1.)),('local',Shared('local',k)),('zero',Shared('local')),('half',Shared('half',k))]
def check(n):
    rows=[]
    for f in [0,.25,.5,.75]:
        conf=configs()
        r=solve_part(n,f,conf,seeds=range(421,429) if not f else [421]);rows+=r
        print(n,f,np.round([np.mean([v['ape'] for v in r if v['model']==m]) for m,_ in conf],5),flush=True)
        for x in r:
            if x['model']=='gauss':
                hist=next(h for h in read('archive') if h['route']==n and h['model']=='gauss' and int(h['seed'])==x['seed'] and float(h['start'])==f)
                np.testing.assert_allclose(x['ape'],float(hist['ape']),atol=1.e-7,rtol=0.)
    save('result/'+n+'-full.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save('full.csv',sum(pool.map(check,['sand','ponds','city','m3ed','summer','winter','rosario']),[]))
