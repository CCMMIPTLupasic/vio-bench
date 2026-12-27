from geometry import *
from consensus import *
choices={'safe':Guard(),'px':Guard(response='raw'),'half':Guard(band=.15),'two':Guard(band=.20),'boost':Guard(band=.20,boost=1.5),'agree':Guard(band=.20,combine='band'),'both':Guard(band=.20,paired=True),'precise':Guard(band=.20,rank=9.),'precise15':Guard(band=.15,rank=9.),'simple':Guard(band=.20,noise=0.)}
def trial(n):
    a=load(n);f=dict(np.load(folder/(n+'-fit.npz')));rows=[]
    for tag,c in choices.items():
        z=dual(f['t'],f,c)
        p=replay(a,z);r=score(n,a,tag,p);r.update(active_pct=100*np.mean(z[:,2]!=0.),avg_pct=100*np.mean(z[:,2]))
        rows.append(r);np.savez_compressed('paths/'+n+'-double-'+tag+'.npz',p=p,z=z)
        print(n,tag,*[round(r[k],4) for k in ('ape','change','along10','across10','active_pct','avg_pct')],flush=True)
    save('double-'+n+'.csv',rows)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(trial,sys.argv[1:]))
