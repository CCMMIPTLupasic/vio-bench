"""Partial restarts of tilt and velocity filters. Original graph and course are retained."""
from blend_safe import *
from bounded import get_cues
dest=Path('turn_cold');dest.mkdir(exist_ok=True)
def cuts(n):
    rows=[];a=load(n);f=dict(np.load(Path('signals')/(n+'-fit.npz'))) if n in cams else None
    for frac in (0.,.10,.20,.25,.30,.40,.50,.60,.70,.75,.80):
        k=2*int(len(a['post'])*frac/2)
        b=a.copy()
        for key in ('native','head','pre','post','gyro','at','live'):b[key]=a[key][k:]
        for key in ('log','cov'):b[key]=a[key][k//2:]
        start=b['post'][0,0]
        warm=int(np.searchsorted(b['at'],start)) if frac else 0
        b['at']=b['at'].copy();b['at'][:warm]=-np.inf
        view={**b,'live':b['live'][warm:]}
        targets=None
        if n in cams:
            g={k1:v[k//2:] for k1,v in f.items()}
            targets=np.column_stack([get_cues(g['t'],g,.20,band,False) for band in (.30,0.)])
        results={}
        for tag in ('reference','both'):
            pos,_=retest(b,modes[tag],targets)
            score=e.score(view,pos[warm:])['ape']
            assert abs(independent(view,pos[warm:])[1]-score)<1e-8
            results[tag]=score
            if frac==0.:
                if tag=='both':e.validate(pos,np.load('blend_safe/'+n+'-both.npz')['p'])
                else:e.validate(pos,np.load('paths/'+n+'-release-extended20.npz')['p'] if n in cams else a['live'])
                if n in cams:
                    solo,_=retest(b,modes[tag],None)
                    results['no_scale_'+tag]=e.score(view,solo)['ape']
                    if tag=='reference':e.validate(solo,a['live'])
        rows.append(dict(route=n,fraction=frac,start=start,discarded=warm,delta=100*(results['both']/results['reference']-1),no_scale_reference=results.get('no_scale_reference',''),no_scale_both=results.get('no_scale_both',''),reference=results['reference'],both=results['both']))
    print(time.strftime('%H:%M:%S'),n,np.round([x['delta'] for x in rows],2),flush=True)
    save(str(dest/(n+'.csv')),rows)
    return rows
if __name__=='__main__':save('turn-cold.csv',sum(map(cuts,('sand','ponds','city','m3ed','summer','winter','rosario','park','garden','grass1','grass2','rough')),[]))
