from posterior import *
from sensitivity import bank
from reference import align,pairs
def diag(n):
    a,g,t,z=load(n);ref=dict(np.load('data/'+n+'-eval.npz'))
    p=np.load('paths/'+n+'-auto.npz')['p']
    j,i=pairs(p[:,0],ref['gt'])
    gt=ref['gt'][i,1:4]
    data=dict(t=p[j,0]-p[j[0],0],gt=gt)
    for m in ['strict','previous','dynamic_mean','auto']:
        v=np.load('paths/'+n+'-'+m+'.npz')['p']
        np.testing.assert_array_equal(v[:,0],p[:,0])
        x=v[j,1:4]+Rotation.from_quat(v[j,4:]).apply(ref['lever'])
        data[m]=align(x,gt)
        data[m+'_err']=np.linalg.norm(data[m]-gt,axis=1)
    np.savez_compressed('paths/'+n+'-aligned.npz',**data)
    rows=[]
    for name in ['previous','dynamic_mean','auto']:
        times=[]
        for _ in range(3):
            start=time.perf_counter()
            if name=='previous':v=extend(a['s'],estimate(a,g,t)[:,0])
            if name=='dynamic_mean':v=np.clip(grid(a,g,t)[:,2],-.2,.2)
            if name=='auto':v=np.clip(bank(a,g,t)[0][:,-2],-.2,.2)
            times.append(1000*(time.perf_counter()-start)/len(g))
        pp=np.load('paths/'+n+'-'+name+'.npz')
        np.testing.assert_allclose(pp['target'],v,atol=1.e-10)
        cnt,v2=independent(ref,pp['p'])
        np.testing.assert_allclose(v2,np.sqrt(np.mean(data[name+'_err']**2)),atol=1.e-7)
        rows.append(dict(route=n,model=name,ms_packet=np.median(times),npacket=len(g)))
    return rows
if __name__=='__main__':save('speed.csv',sum(map(diag,ROUTES),[]))
