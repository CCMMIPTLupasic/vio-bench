from summary import *
from diagnose import reference,net
from reference import align,pairs
from scipy.spatial.transform import Rotation as R
def extract(n,raw):
    def arr(m,key='ape',cold=False):
        selected=[x for x in raw if x['route']==n and x['model']==m and (float(x['start'])>0)==cold]
        return np.array([float(x[key]) for x in sorted(selected,key=lambda x:(float(x['start']),int(x['seed'])))])
    strict=float(next(x['base'] for x in read('strict_archive') if x['model']=='auto' and x['route']==n))
    rows=[]
    for m in ['base','double','gauss','local','half','zero','fixed','continuous']:
        u=arr(m);c=arr(m,cold=True)
        assert len(u)==8 and len(c)==3
        vals=dict(route=n,model=m,ape=u.mean(),low=u.min(),high=u.max(),p95=arr(m,'p95').mean(),across10=arr(m,'across10').mean(),strict=strict,strict_pct=100*(u.mean()/strict-1))
        for key in ['base','gauss','fixed']:
            b=arr(key);d=arr(key,cold=True)
            rel=100*(c/d-1)
            vals[key+'_pct']=100*(u.mean()/b.mean()-1)
            vals[key+'_wins']=int(sum(u<b))
            vals[key+'_starts']=int(sum(c<d));vals[key+'_worst']=max(rel)
            vals[key+'_mean']=np.mean(rel)
        rows.append(vals)
    return rows
def headings(n):
    ts=np.load('data/'+n+'.npz')['head'][:,0]
    G,pos,up,good=reference(n,ts)
    i,j=np.flatnonzero(good)[[0,-1]]
    rows=[];draw={}
    for tag in ['base','gauss','fixed','continuous']:
        if tag=='base':p=np.load('inputs/'+n+'-auto.npz')['p']
        else:p=np.load('result/'+n+('-check.npz' if tag=='gauss' else '-new.npz'))[tag]
        np.testing.assert_array_equal(ts,p[:,0])
        b=next(x for x in read('substitution') if x['route']==n)
        l,h=[np.argmin(abs(ts-float(b[k]))) for k in ('start','end')]
        rr=R.from_quat(p[:,4:])
        turn=net(rr[l:h].inv()*rr[l+1:h+1],G[l:h+1],up)
        q=(G[i]*rr[i].inv()*rr[i:j+1]*G[i:j+1].inv()).as_quat()
        yaw=(np.rad2deg(2*np.arctan2(np.einsum('ij,j->i',q[:,:3],up),q[:,3]))+180)%360-180
        rows.append(dict(route=n,model=tag,start=ts[l],end=ts[h],yaw=turn,terminal=yaw[-1],rmse=np.mean(yaw**2)**.5))
        draw['time']=ts[i:j+1];draw[tag]=yaw
    np.savez_compressed('result/'+n+'-plot.npz',**draw)
    return rows
if __name__=='__main__':
    data=[x for x in read('archive') if x['model']!='gauss']+read('full')+read('additional')
    rows=sum([extract(n,data) for n in ROUTES],[])
    save('comparison.csv',rows)
    save('heading.csv',sum(map(headings,ROUTES[:4]),[]))
    for m in ['base','gauss','local','zero','fixed','continuous']:
        a=[x for x in rows if x['model']==m]
        print(m,np.round([x['ape'] for x in a],5))
        print('mean vs strict,base,gauss',np.round([np.mean([x[k+'_pct'] for x in a]) for k in ('strict','base','gauss')],4))
        for k in ['base','gauss','fixed']:
            print(k,'wins, starts, worst,mean',sum(x[k+'_wins'] for x in a),sum(x[k+'_starts'] for x in a),round(max(x[k+'_worst'] for x in a),3),round(np.mean([x[k+'_mean'] for x in a]),3))
