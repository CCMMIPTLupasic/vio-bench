from summary import *
from info_model import MODES as m1
from colored import MODES as m2
names=['continuous','gauss','gated','slow','static','long',*m1,*m2,'geometry','past','gap','online','absolute','normalized','weight_replace','weight_past','weight_none']
def aggregate():
    allrows=sum([read(m) for m in ['estimated','controls','additional','full','moment_runs','info_runs','colored_runs','visual_runs','center_runs','weight_runs']],[])
    joint=sum([read(m) for m in ['joint','cross','challenge','moment_stress','info_stress','colored_stress','visual_stress','center_stress','weight_stress']],[])
    D={(v['route'],v['model'],float(v['start']),int(v['seed'])):float(v['ape']) for v in allrows}
    J={(v['route'],v['model'],float(v['gain'])):float(v['ape']) for v in joint if v['test']=='joint'}
    out=[];rel=[]
    for m in names:
        z=[]
        for n in ROUTES:
            x=[D[n,m,0,k] for k in range(421,429)]
            r=dict(route=n,model=m,ape=np.mean(x),low=min(x),high=max(x),single=x[0],neg=J[n,m,-.01],pos=J[n,m,.01])
            z.append(r['ape'])
            out.append(r)
        if m=='continuous':fixed=np.array(z)
        v=np.array(z)/fixed-1.
        rest=[D[n,m,f,421]/D[n,'continuous',f,421]-1 for n in ROUTES for f in (.25,.5,.75)]
        rel.append(dict(model=m,mean=np.mean(v)*100,wins=sum(v<0),restarts=100*np.mean(rest),restart_wins=sum(x<0 for x in rest)))
        print(m,np.round([np.mean(v)*100,np.mean(rest)*100,J['sand',m,-.01],J['sand',m,.01]],4))
    save('scores.csv',out);save('deltas.csv',rel)
    vals={}
    for f in ['moment_forecast','info_forecast','colored_forecast']:
        for row in read(f):vals[row['route'],row['model']]=row
    forecasts=[]
    for m in dict.fromkeys(r['model']for r in vals.values()):
        g=[r for r in vals.values() if r['model']==m]
        row=dict(model=m)
        for k,w in (('rmse','count'),('rmse_turn','nturn')):
            row[k]=np.sqrt(np.average([float(r[k])**2 for r in g],weights=[int(r[w]) for r in g]))
            row[w]=sum(int(r[w]) for r in g)
        forecasts.append(row)
    save('angle_scores.csv',forecasts)
if __name__=='__main__':aggregate()
