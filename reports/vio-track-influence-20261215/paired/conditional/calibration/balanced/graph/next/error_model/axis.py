"""Sensitivity of the supplementary X-axis veto on the same sequences."""
from angular import *
from tools.native_joint.turn_gain import TurnGain, _fit
from tools.native_joint.turn_check import confirmed_gain
from run_stream import replay
from score import score

def diagnostic(n):
    a=load(n,'main')
    z=np.array([[float(r[k]) for k in ('t','gx','gy','vx','vy')] for r in csv.DictReader(open(here/('klt-'+n+'.csv'))) if r['area']=='all' and r['direction']=='forward'])
    j,t,g,v=map(np.asarray,zip(*segments(a)))
    for case in ('clean','gyro','graph','both_visual'):
        for d in ([0] if case=='clean' else [-.05,-.03,.03,.05]):
            gx=g.copy()
            vx=v.copy()
            u=z[:,2].copy()
            w=z[:,4].copy()
            if case=='gyro':
                gx[:,1]*=1+d
                u*=1+d
            if case in ('graph','both_visual'):vx[:,1]*=1+d
            if case=='both_visual':w*=1+d
            model=TurnGain(np.eye(3))
            i=0
            for end,count in a['edges'][24::10]:
                while i<len(j) and j[i]<=end:
                    model.history.append((gx[i,:2],vx[i,:2]-gx[i,:2]))
                    i+=1
                model.update()
                pre=z[:,0]<a['native'][end,0]-a['native'][0,0]-1.e-5
                pre[np.flatnonzero(pre)[:-1024]]=False
                m,sd=_fit(u[pre],w[pre]-u[pre]) if pre.sum()>=10 else (0.,1.)
                mx,sx=_fit(z[pre,1],z[pre,3]-z[pre,1]) if pre.sum()>=10 else (0.,1.)
                k=confirmed_gain(model.gain,m,sd)
                yield dict(ds=n,case=case,delta=d,t=a['native'][end,0]-a['native'][0,0],gain=k,x=mx,y=m,z=(abs(m)-abs(mx))/np.hypot(sx,sd))
if __name__=='__main__':
    rows=[r for n in routes for r in diagnostic(n)]
    save('axis.csv',rows)
    for n in ['rosario','park']:
        sub=[r for r in rows if r['ds']==n and r['gain'] and ((n=='rosario' and r['case']=='clean') or (n=='park' and r['case']=='graph'))]
        print(n,np.round([r['z'] for r in sub],2))
    for cutoff in [0,1,2,3]:
        for case in ['clean','graph','gyro','both_visual']:
            part=[r for r in rows if r['case']==case and (r['ds']=='rosario')==(case=='clean') and r['gain'] and r['z']>=cutoff]
            print(cutoff,case,len(part),len(set((r['ds'],r['delta']) for r in part)))
