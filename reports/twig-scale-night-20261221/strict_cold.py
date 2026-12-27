"""Partial cold starts and 2x2 controls with the same estimated KLT rotations."""
from klt_turn import *
from bounded import get_cues
from tools.native_joint import metric_stereo as ms
def strict(safe,relaxed,bias,threshold):
    if not np.isfinite(bias) or bias*relaxed<=0.:return 0.
    return relaxed*bias**4/(bias**4+threshold**4)
ms.supported=strict
dest=Path('strict_cold');dest.mkdir(exist_ok=True)
def cuts(n):
    rows=[];a=load(n);f=dict(np.load(Path('signals')/(n+'-fit.npz')))
    Q=np.load('klt_turn/'+n+'.npz')
    for frac in (0.,.10,.20,.25,.30,.40,.50,.60,.70,.75,.80):
        k=2*int(len(a['post'])*frac/2);b=a.copy()
        for key in ('native','head','pre','post','gyro','at','live'):b[key]=a[key][k:]
        for key in ('log','cov'):b[key]=a[key][k//2:]
        start=b['post'][0,0]
        warm=int(np.searchsorted(b['at'],start)) if frac else 0
        b['at']=b['at'].copy();b['at'][:warm]=-np.inf
        view={**b,'live':b['live'][warm:]}
        g={k1:v[k//2:] for k1,v in f.items()}
        targets=np.column_stack([get_cues(g['t'],g,.20,band,False) for band in (.30,0.)])
        results={}
        for tag in ('none','both'):
            def invoke(cues):
                rot=Third(*modes['both']);rot.candidate=R.from_rotvec(Q['increments'][k:]);rot.ok=Q['valid'][k:];rot.kind=tag
                return replay_klt(b,rot,cues)
            pos,trace=invoke(targets)
            score=e.score(view,pos[warm:])['ape']
            assert abs(independent(view,pos[warm:])[1]-score)<1e-8
            results[tag]=score
            if frac==0.:
                if tag=='both':
                    np.savez_compressed('paths/'+n+'-strict.npz',p=pos,trace=trace)
                    e.validate(pos,np.load('gated_turn/'+n+'-4.npz')['p'])
                else:e.validate(pos,np.load('paths/'+n+'-smooth-motion4.npz')['p'])
                solo,_=invoke(None);results['no_scale_'+tag]=e.score(view,solo)['ape']
                if tag=='none':e.validate(solo,a['live'])
        rows.append(dict(route=n,fraction=frac,start=start,discarded=warm,delta=100*(results['both']/results['none']-1),no_scale_reference=results.get('no_scale_none',''),no_scale_both=results.get('no_scale_both',''),reference=results['none'],both=results['both']))
    print(time.strftime('%H:%M:%S'),n,np.round([x['delta'] for x in rows],2),flush=True)
    save(str(dest/(n+'.csv')),rows)
    return rows
if __name__=='__main__':save('strict-cold.csv',sum(map(cuts,('sand','ponds','city','m3ed','summer','winter','rosario')),[]))
