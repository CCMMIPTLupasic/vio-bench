from trace_turn import *
from split import solve
from reference import publish
def run_one(n,tags=None,seeds=(421,),source='cache',dest='paths'):
    a,g,t,z=load(n);v,ref=dataset(n)
    o=dict(np.load('inputs/'+n+'-obs.npz'))
    groups=np.split(o['rows'],o['cut'][:-1])
    data=np.load(source+'/'+n+'.npz')
    rows=[];out={}
    old={(r['route'],r['model']):float(r['single'])for r in read('paths')}
    for tag in tags or [m[:-3]for m in data.files if m.endswith('_us')]:
        u=data[tag+'_us']
        h=np.array([packet_features(u[2*l:2*l+3],groups[l],o['K'],o['T'],FB[n]) for l in range(len(t)-1)])
        inp=dict(a,poses=u)
        est=np.clip(bank(inp,h,t)[0][:,-2],-.2,.2)
        out[tag+'_scale']=est
        for seed in seeds:
            signal=np.load('features/'+n+('' if seed==421 else str(seed))+'.npz')['z']
            w=get_weights(t,signal)
            q=solve(dict(inp,s=est),t,w)
            path=publish(inp,q)
            if seed==421:out[tag+'_q']=q;out[tag+'_path']=path
            m=score(ref,path);cnt,ape=independent(ref,path)
            assert cnt==m['paired'] and abs(ape-m['ape'])<1.e-6
            if tag in ('base','weight') and seed==421:
                np.testing.assert_allclose(ape,old[n,{'base':'continuous','weight':'softpoint'}[tag]],atol=1.e-7,rtol=0.)
            rows.append(dict(route=n,model=tag,seed=seed,**m))
        print(n,tag,round(m['ape'],6),flush=True)
    np.savez_compressed(dest+'/'+n+'.npz',**out)
    save(dest+'/'+n+'.csv',rows)
    return rows
if __name__=='__main__':
    Path('paths').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:save('transfer.csv',sum(pool.map(run_one,['city','sand','ponds','m3ed','summer','winter','rosario']),[]))
