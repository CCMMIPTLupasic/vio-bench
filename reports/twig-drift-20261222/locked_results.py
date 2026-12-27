from build import *
ALL=ROUTES+['summer','winter','rosario']
def get(n,k):
    src='blend'if n in ROUTES else 'transfer'
    if k not in ('base','far_mixture'):src='locked'
    return np.array([float(r['ape'])for r in read(src+'.csv')if r['route']==n and r['model']==k and float(r.get('start',0))==0])
def summary():
    z=[]
    for n in ALL:
        a,b,g,c=[get(n,k)for k in ('base','far_mixture','control','filtered')]
        assert all(len(q)==8 for q in (a,b,g,c))
        rows=[r for r in read('locked.csv')if r['route']==n]
        phase=[100*(c[0]/a[0]-1)]+[float(r['pct'])for r in rows if r['model'].startswith('phase')]
        reset=[float(r['pct'])for r in rows if float(r['start'])>0]
        assert len(reset)==3
        v=dict(route=n,base=a.mean(),raw=b.mean(),gyro=g.mean(),final=c.mean(),change=100*(c.mean()/a.mean()-1),visual=100*(c.mean()/g.mean()-1),wins=int((c<a).sum()),phase_min=min(phase),phase_max=max(phase),phase_wins=int((np.array(phase)<0).sum()),phases=len(phase),reset25=reset[0],reset50=reset[1],reset75=reset[2])
        z.append(v);print(n,np.round(list(v.values())[1:],5))
    save('locked_summary.csv',z)
    resets=np.array([[a[k]for k in ('reset25','reset50','reset75')]for a in z])
    print('restart',resets.mean(),resets.min(),resets.max(),(resets<0).sum())
if __name__=='__main__':summary()
