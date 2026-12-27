from summary import *
methods=['continuous','isotropic','parallel','gyro','softpoint','shuffle','local','soft_shuffle','cross','short','joint_soft']
def scores():
    runs=sum([read(m) for m in ['additional','parallax_runs','second_runs','third_runs','bias_runs']],[])
    D={(v['route'],v['model'],int(v['seed']),float(v['start'])):float(v['ape'])for v in runs}
    tests=read('cross')+read('parallax_stress')+read('second_stress')
    J={(v['route'],v['model'],float(v['gain'])):float(v['ape']) for v in tests if v['test']=='joint'}
    out=[];rel=[]
    for m in methods:
        v=[]
        for n in ROUTES:
            x=[D[n,m,k,0] for k in range(421,429)]
            v.append(np.mean(x))
            out.append(dict(route=n,model=m,ape=np.mean(x),low=min(x),high=max(x),single=x[0],neg=J.get((n,m,-.01),np.nan),pos=J.get((n,m,.01),np.nan)))
        if m=='continuous':fixed=np.array(v)
        r=np.array(v)/fixed-1.
        rest=np.array([D[n,m,421,f]/D[n,'continuous',421,f]-1 for n in ROUTES for f in (.25,.5,.75)])
        rel.append(dict(model=m,mean=r.mean()*100,wins=sum(r<0),median=np.median(r)*100,restarts=rest.mean()*100,restart_wins=sum(rest<0)))
        print(m,np.round(v,4),np.round([100*r.mean(),100*rest.mean()],4))
    save('paths.csv',out);save('deltas.csv',rel)
    for k in ('all_angles','extra_scores'):
        for m in ['base','softpoint','gyro','soft_shuffle' if k=='all_angles' else 'shuffle']:
            a=[r for r in read(k) if r['model']==m]
            weights=np.array([int(r['n']) for r in a])
            print(k,m,weights.sum(),np.sqrt(np.average([float(r['rmse'])**2 for r in a],weights=weights)))
    a=read('region_tracks')
    for b in ('1','0'):
        w=np.array([float(r['weight']) for r in a if r['region']==b])
        print('region',b,len(w),np.median(w),np.sum(w))
if __name__=='__main__':scores()
