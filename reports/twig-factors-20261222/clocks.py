from signals import *
from clock_model import delay,retime,prefix,at
import json
FIX=-json.load(open('rotation.json'))['klt_time'][3]
def clocks(n):
    a=data(n);t=a['t'];s=a['stamps'];w=a['rates']
    npz=np.load(f'signals/{n}.npz')
    p=np.load('optical/'+n+'.npz')['pnp'][:,:3]
    traces={}
    rows=[]
    for name,v,linear in [('pnp',p,False),('klt',npz['vis'],False),('linear',p,True)]:
        x=delay(t,s,w,v,linear)
        i=len(t)//2
        k=s.searchsorted(t[i]+.016,'right')+1
        if k>=2:
            before=delay(t[:i+1],s[:k],w[:k],v[:i],linear)
            np.testing.assert_allclose(x[:i],before,atol=1.e-9)
        traces[name]=x
        rows.append(dict(route=n,model=name,end_ms=x[-1,0]*1000,mean_ms=x[:,0].mean()*1000,ten_ms=x[min(len(x)-1,np.searchsorted(t,t[0]+10)),0]*1.e3,sd_ms=x[-1,1]*1.e3))
    np.savez_compressed('clocks/'+n+'.npz',**traces)
    print(n,[(r['model'],round(r['ten_ms'],2),round(r['end_ms'],2))for r in rows],flush=True)
    return rows
if __name__=='__main__':
    Path('clocks').mkdir(exist_ok=True)
    save('clocks.csv',sum(map(clocks,ALL+list(CAL)+SPOT),[]))
