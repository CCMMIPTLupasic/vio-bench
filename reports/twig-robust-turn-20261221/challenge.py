"""Recalculate the entire downstream path from the measured pre-tilt poses, including scale."""
from full import *
from stress import adjust
from reference import score,independent
from native.turn_consensus import TurnConsensus
def cases(n,count):
    yield 'clean',0.
    for gain in [-.01,.01,-.0075,.0075]:
        yield 'joint',gain
    if n in ('ponds','sand','city','m3ed'):
        for gain in [-.01,.01]:
            yield 'graph',gain
            yield 'klt',gain
            yield 'burst',gain
def stress_run(n):
    a,g,t,z=load(n);ref=dict(np.load('inputs/'+n+'-ref.npz'))
    o=dict(np.load('inputs/'+n+'-obs.npz'))
    inc=np.load('result/'+n+'-angles.npz')['base']
    groups=np.split(o['rows'],o['cut'][:-1])
    w=get_weights(t,z)
    rows=[]
    for typ,amount in cases(n,len(inc)):
        gain=amount
        if typ=='burst':
            tt=ref['native'][:-1,0];f=(tt-tt[0])/(tt[-1]-tt[0]);gain=np.where((f>=.35)&(f<=.55),amount,0.)[:,None]
        other,klt=adjust(ref,inc,gain)
        if typ=='graph':klt=inc
        if typ=='klt':other=ref
        vals=[]
        for tag,policy in [('base',TurnConsensus()),('gauss',Model('gauss',1.)),('local',Shared('local',value()))]:
            us,tr=poses(other,klt,policy)
            h=np.array([packet_features(us[2*l:2*l+3],groups[l],o['K'],o['T'],FB[n]) for l in range(len(t)-1)])
            inp=dict(a,poses=us)
            est=np.clip(bank(inp,h,t)[0][:,-2],-.2,.2)
            path=run(inp,t,est,w)
            m=score(ref,path);cnt,v=independent(ref,path)
            assert m['paired']==cnt and abs(m['ape']-v)<1.e-6
            vals.append(v)
            rows.append(dict(route=n,model=tag,test=typ,gain=amount,**m))
        print(n,typ,amount,np.round(vals,4),flush=True)
    save('result/'+n+'-challenge.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:save('challenge.csv',sum(pool.map(stress_run,['sand','ponds','city','m3ed','summer','winter','rosario']),[]))
