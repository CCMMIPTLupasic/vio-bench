from summary import *
def results(plus=[]):
    data=read('additional')+read('second_runs')+read('factor')+plus
    D={(v['route'],v['model'],int(v['seed']),float(v['start'])):float(v['ape'])for v in data}
    tags=['continuous','softpoint','open','open_w','solo_b','solo_w']+list(dict.fromkeys(x['model'] for x in plus))
    out=[];rel=[]
    for m in tags:
        run=np.array([[D[n,m,k,0] for k in range(421,429)] for n in ROUTES])
        v=run.mean(axis=1)
        rest=np.array([[D[n,m,421,f] for f in (.25,.5,.75)]for n in ROUTES])
        if m=='continuous':fixed=v;rest0=rest;run0=run
        r=v/fixed-1.;s=rest/rest0-1.
        for j,n in enumerate(ROUTES):
            out.append(dict(route=n,model=m,ape=v[j],pct=100*r[j],wins=(run[j]<run0[j]).sum(),restarts=100*s[j].mean(),worst=100*s[j].max()))
        rel.append(dict(model=m,mean=r.mean()*100,wins=sum(r<0),median=np.median(r)*100,restarts=s.mean()*100,restart_wins=(s<0).sum(),restart_worst=s.max()*100))
        print(m,np.round(v,4),np.round(100*r,3),np.round([100*r.mean(),100*s.mean(),s.max()*100],4))
    save('means.csv',out);save('effect.csv',rel)
if __name__=='__main__':results()
