from summary import *
methods=['continuous','no_visual','short','long_visual','constant','fixed_visual','gaussian3','state_only']
def main():
    clean=read('additional')+read('bias_runs')+read('control_runs')
    stress=read('cross')+read('bias_stress')+read('control_stress')
    data={(r['route'],r['model'],int(r['seed']),float(r['start'])):float(r['ape']) for r in clean}
    J={(r['route'],r['model'],float(r['gain'])):float(r['ape']) for r in stress if r['test']=='joint'}
    out=[];rel=[]
    for m in methods:
        v=[]
        for n in ROUTES:
            x=[data[n,m,k,0] for k in range(421,429)]
            v.append(np.mean(x))
            out.append(dict(route=n,model=m,ape=np.mean(x),low=min(x),high=max(x),single=x[0],neg=J[n,m,-.01],pos=J[n,m,.01]))
        s=dict(model=m)
        for ref in ('continuous','no_visual'):
            u=[np.mean([data[n,ref,k,0] for k in range(421,429)]) for n in ROUTES]
            r=np.array(v)/np.array(u)-1
            rest=np.array([data[n,m,421,f]/data[n,ref,421,f]-1 for n in ROUTES for f in (.25,.5,.75)])
            s.update({ref+'_avg':r.mean()*100,ref+'_wins':sum(r<0),ref+'_restart_pct':rest.mean()*100,ref+'_restart_wins':sum(rest<0)})
        rel.append(s)
        print(m,np.round(v,4),np.round([s['continuous_avg'],s['no_visual_avg'],s['continuous_restart_pct'],J['sand',m,-.01]],3))
    save('bias_scores.csv',out);save('bias_relative.csv',rel)
if __name__=='__main__':main()
