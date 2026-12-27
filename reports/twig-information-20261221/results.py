from summary import read,save,ROUTES,matrix,col,np
from pathlib import Path
models=['continuous','gated','smooth','slow','equal','dual','long','output','null','null_long','null_output']
def build():
    baselines=matrix('compare')
    allrows=sum([read(m) for m in ['estimated','controls','additional','moment_runs','null_runs','extra_runs']],[])
    joint=sum([read(m) for m in ['joint','cross','moment_stress','null_stress','extra_stress']],[])
    D={(v['route'],v['model'],float(v['start']),int(v['seed'])):float(v['ape']) for v in allrows}
    J={(v['route'],v['model'],float(v['gain'])):float(v['ape']) for v in joint if v['test']=='joint'}
    out=[]
    for n in ROUTES:
        for m in models:
            x=[D[n,m,0,k] for k in range(421,429)]
            r=dict(route=n,model=m,ape=np.mean(x),low=min(x),high=max(x),single=x[0],neg=J[n,m,-.01],pos=J[n,m,.01])
            if (n,m) in baselines:
                for k in ('ape','single','neg','pos'):np.testing.assert_allclose(r[k],float(baselines[n,m][k]),atol=1.e-7,rtol=0.)
            out.append(r)
    save('moment_summary.csv',out)
    base=matrix('moment_summary')
    scores=[]
    for m in models:
        x=col(base,m,'ape')
        r=dict(model=m)
        for ref in ('continuous','smooth','slow'):
            rel=x/col(base,ref,'ape')-1.
            rest=[D[n,m,f,421]/D[n,ref,f,421]-1 for n in ROUTES for f in (.25,.5,.75)]
            r.update({ref+'_avg':np.mean(rel)*100,ref+'_wins':sum(rel<0),ref+'_restart_pct':np.mean(rest)*100,ref+'_restart_wins':sum(v<0 for v in rest)})
        scores.append(r)
        print(m,x.round(4),'avg% vs fixed, smooth, slow',np.round([r[k+'_avg'] for k in ('continuous','smooth','slow')],3),'sand ±',np.round([base['sand',m][k] and float(base['sand',m][k])for k in ('neg','pos')],2))
    save('relative.csv',scores)
    f=read('moment_forecast')
    forecasts=[]
    for m in dict.fromkeys(r['model']for r in f):
        g=[r for r in f if r['model']==m]
        row=dict(model=m)
        for k,w in (('rmse','count'),('rmse_turn','nturn')):
            row[k]=np.sqrt(np.average([float(r[k])**2 for r in g],weights=[int(r[w]) for r in g]))
            row[w]=sum(int(r[w]) for r in g)
        forecasts.append(row)
    save('pooled.csv',forecasts)
if __name__=='__main__':build()
