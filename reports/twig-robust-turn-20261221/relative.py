from diagnose import reference,net
from summary import *
from scipy.spatial.transform import Rotation as R
def angles(n):
    a=dict(np.load('inputs/'+n+'-ref.npz'))
    t=a['pre'][:,0];G,pos,up,ok=reference(n,t)
    g=G[:-1].inv()*G[1:]
    s=next(x for x in read('substitution') if x['route']==n)
    i,j=[np.argmin(abs(t-float(s[k]))) for k in ('start','end')]
    increments=dict(np.load('result/'+n+'-epi.npz'));increments.pop('sd')
    increments['klt']=np.load('result/'+n+'-angles.npz')['base']
    for k in ['pre','native']:
        rot=R.from_quat(a[k][:len(t),4:])
        increments[k]=(rot[:-1].inv()*rot[1:]).as_rotvec()
    common=ok[:-1]&ok[1:]
    for v in increments.values():common&=np.isfinite(v).all(1)
    w=np.rad2deg(np.einsum('ij,j->i',(G[1:]*G[:-1].inv()).as_rotvec(),up))
    rows=[]
    for tag,v in increments.items():
        valid=np.isfinite(v).all(1)
        err=np.rad2deg(np.einsum('ij,j->i',(G[:-1]*R.from_rotvec(np.nan_to_num(v))*G[1:].inv()).as_rotvec(),up))
        allv=np.where(common[:,None],v,increments['gyro'])
        for label,mask in [('turn',common&(t[:-1]>=t[i])&(t[:-1]<t[j])),('all',common)]:
            x,y=w[mask],err[mask]
            rows.append(dict(route=n,model=tag,group=label,steps=len(x),gt=x.sum(),total=y.sum(),avg_abs=np.mean(abs(y)),slope_pct=100*np.sum(x*y)/np.sum(x*x),net_turn=net(R.from_rotvec(allv[i:j]),G[i:j+1],up)))
    return rows
if __name__=='__main__':
    rows=sum(map(angles,ROUTES[:4]),[])
    save('relative.csv',rows)
    for x in rows:
        if x['group']=='turn':print(x['route'],x['model'],x['steps'],np.round([x[k] for k in ('net_turn','avg_abs','slope_pct')],4))
