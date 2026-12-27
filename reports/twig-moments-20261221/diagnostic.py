"""Offline diagnostic. Does consistency predict a useful correction in the next 1.2 s?"""
from predict_moments import reference,R,read_obs,ROUTES,save,np
from moments import track
def test(n):
    o=read_obs(n)
    t=o['t'];w=o['omega'];dt=o['dt']
    G,_,up,valid=reference(n,t)
    raw=np.load('result/'+n+'-epi.npz')['gyro']
    delta=(G[:-1].inv()*G[1:])*R.from_rotvec(np.nan_to_num(raw)).inv()
    gt=(delta.as_rotvec()*o['axis']).sum(axis=1)/dt
    ok=np.isfinite(w)&valid[:-1]&valid[1:]&np.isfinite(gt)
    x=track(o,'output')
    rows=[]
    for j in range(1,len(dt)-9,10):
        l=slice(j,j+10)
        if not ok[l].all() or not ok[j-1]:continue
        dw=w[l];d=dt[l]
        e=d@(o['old'][j-1]-gt[l])
        b,k,rb,rk=x[j-1,:4]
        for tag,r,change in [('bias',rb,d.sum()*(b-o['old'][j-1])),('scale',rk,k*(d@dw))]:
            rows.append(dict(route=n,start=t[j],component=tag,weight=r,old_err=np.rad2deg(e),new_err=np.rad2deg(e+change),
                improvement=int(abs(e+change)<abs(e)),turn=abs(np.rad2deg(d@dw))))
    for tag in ['bias','scale']:
        a=sorted([row for row in rows if row['component']==tag],key=lambda row:row['weight'])
        count=len(a)//4
        for i,row in enumerate(a):row['group']='low' if i<count else ('high' if i>=len(a)-count else 'mid')
    return rows
if __name__=='__main__':
    rows=sum(map(test,ROUTES[:4]),[])
    save('diagnostic.csv',rows)
    for tag in ['bias','scale']:
        for g in ['low','high','mid']:
            a=[r for r in rows if r['component']==tag and r['group']==g]
            print(tag,g,len(a),sum(r['improvement'] for r in a),np.round([np.mean([r[k]**2 for r in a])**.5 for k in ('old_err','new_err')],5),np.round([np.mean([r['improvement'] for r in a if r['route']==n])for n in ROUTES[:4]],3))
