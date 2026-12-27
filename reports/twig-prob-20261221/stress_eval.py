from trace_turn import *
from stress import adjust
def evaluate(n):
    v,ref=dataset(n)
    a,g,t,z=load(n);w=get_weights(t,z)
    o=dict(np.load('inputs/'+n+'-obs.npz'))
    groups=np.split(o['rows'],o['cut'][:-1])
    out=[]
    for gain in [-.01,.01]:
        other,inc=adjust(ref,v['softpoint'],gain)
        for tag,key in [('open_w','nogate'),('solo_w','solo')]:
            u,_=poses(other,inc,RobustTurn(rate_correction=value(),mode=key))
            h=np.array([packet_features(u[2*l:2*l+3],groups[l],o['K'],o['T'],FB[n]) for l in range(len(t)-1)])
            inp=dict(a,poses=u)
            path=run(inp,t,np.clip(bank(inp,h,t)[0][:,-2],-.2,.2),w)
            m=score(ref,path);cnt,ape=independent(ref,path)
            assert cnt==m['paired'] and abs(ape-m['ape'])<1.e-6
            out.append(dict(route=n,model=tag,gain=gain,**m))
            print(n,gain,tag,m['ape'],flush=True)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:save('stress_new.csv',sum(pool.map(evaluate,['sand','ponds','m3ed','city','summer','winter','rosario']),[]))
