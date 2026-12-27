from stats_run import *
from night import masks,box,black,white
def main():
    rows=[];summary=[];gates=[];metrics=[]
    for f in [0,.5,.25,.75]:
        for inj in ([0.,-.5,.5] if f==0 else [0.]):
            for mode in ('base','old','strict_signed'):
                summary.append(describe(mode,f,inj))
                for n in ns:
                    path=filename(n,mode,f,inj)
                    r=read(path)[0];data=np.load(path+'.npz');h=data['h'];p=data['path']
                    ref=np.load(filename(n,'base',f,inj)+'.npz')['path']
                    np.testing.assert_array_equal(p[:,0],ref[:,0])
                    updates=np.flatnonzero(np.diff(h[:,3]) < -1.e-13)
                    rows.append(dict(**r,seen_updates=len(updates),last_seen=updates[-1] if len(updates) else -1))
    save('details',rows);save('overall',summary)
    a=obs('hall_night')
    v=a['rows'][a['cut'][151]:a['cut'][152]]
    v=v[v[:,0]==0]
    b,w=masks(304,v)
    np.savez('points.npz',xy=v[:,2:4],marked=b|w,boxes=np.array([box(304,t)for t in (black,white)]))
    for n in ns:
        for f in [0.,.5]:
            a=obs(n);cut=np.r_[0,a['cut']];offset=int((len(a['t'])//2)*f)
            h=np.load(filename(n,'strict_signed',f,0)+'.npz')['h']
            minimum=[]
            for j in np.flatnonzero(h[:,13]):
                section=a['rows'][cut[offset+j]:cut[offset+j+1]]
                quad=(section[:,2]>a['K'][0,2]).astype(int)+2*(section[:,3]>a['K'][1,2])
                minimum.append(np.bincount(quad,minlength=4).min())
            gates.append(dict(route=n,start=f,packets=len(h),accepted=len(minimum),eligible=sum(np.array(minimum)>=10),covered=np.mean(h[:,6]!=0)))
    save('coverage',gates)
    for p in sorted(Path('runs').glob('*.csv')):metrics.extend(read(str(p)[:-4]))
    save('all_runs',metrics)
if __name__=='__main__':main()
