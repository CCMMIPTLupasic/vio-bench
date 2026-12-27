"""Diagnostic sensitivity of the rate fit to time alignment, reference noise and scene removal."""
from physical import *
from prior import CAL,value
def deltas(n):
    a=load(n);rows=[]
    for delta in [-.005,-.0025,0.,.0025,.005]:
        obs=dict(a,stamps=a['stamps']+delta)
        t,w,err=sample(obs);rows2=[]
        for k in [5,10,20]:
            for off in range(k):
                m=(len(w)-off)//k
                x=w[off:off+k*m].reshape(m,k).mean(1)
                e=err[off:off+k*m].reshape(m,k).mean(1)
                b1=fit(x,e)[1]
                b2=fit(x+e,e)[1]
                rows2.append((k,b1,b2/(1.-b2)))
        for k in [5,10,20]:
            u=np.array([v[1:] for v in rows2 if v[0]==k])*100
            rows.append(dict(route=n,delay_ms=delta*1000,steps=k,normal=np.median(u[:,0]),inverse=np.median(u[:,1]),minimum=min(u[:,0]),maximum=max(u[:,0])))
    return rows
if __name__=='__main__':
    rows=sum(map(deltas,CAL+('sand','ponds','m3ed','city','spot_easy','spot_hard')),[])
    save('offsets.csv',rows)
    for k in [5,10,20]:
        for ms in [-5,-2.5,0,2.5,5]:
            subset=[r for r in rows if r['route'] in CAL and r['steps']==k and r['delay_ms']==ms]
            ans=np.array([[r['normal'],r['inverse']] for r in subset])
            print(k,ms,np.round(np.median(ans,0),4),np.round([np.median(np.delete(ans[:,0],i)) for i in range(len(CAL))],4))
