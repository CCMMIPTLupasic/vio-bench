from summary import *
def results():
    runs=[r for r in read('additional')if r['model']=='continuous']+read('main')+read('ar_trials')+read('ar_full')
    d={(r['route'],r['model'],int(r['seed']),float(r['start'])):float(r['ape'])for r in runs}
    methods=list(dict.fromkeys(r['model']for r in runs))
    assert len(d)==len(runs)==len(methods)*7*11
    rows=[];rel=[]
    for m in methods:
        x=np.array([[d[n,m,k,0.]for k in range(421,429)] for n in ROUTES])
        v=x.mean(1)
        w=np.array([[d[n,m,421,f]for f in [.25,.5,.75]]for n in ROUTES])
        if m=='continuous':base=v;old=x;control=w
        pct=100*(v/base-1);restart=100*(w/control-1)
        for i,n in enumerate(ROUTES):
            rows.append(dict(route=n,model=m,ape=v[i],delta=pct[i],paired_wins=(x[i]<old[i]).sum(),restarts=restart[i].mean(),worst=restart[i].max()))
        rel.append(dict(model=m,mean=pct.mean(),median=np.median(pct),wins=(pct<0).sum(),restart=restart.mean(),restart_wins=(restart<0).sum(),restart_worst=restart.max()))
        print(m,np.round(v,4),np.round([pct.mean(),np.median(pct),restart.mean(),restart.max()],3))
    save('paths_prob.csv',rows);save('effect_prob.csv',rel)
if __name__=='__main__':results()
