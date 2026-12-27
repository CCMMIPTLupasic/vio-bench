"""Learn a bounded signed shift by conditional likelihood. Evaluation labels never enter the solver."""
from signed import vector
from conditional import *
def correction(delta,params):
    gain,radius=params
    return delta*(gain/np.hypot(1.,np.linalg.norm(delta,axis=1)/radius))[:,None]

def labels(n):
    z=read_route(n)
    d,k=vector(np.load('measurements/'+n+'-stencil.npz')['data'][z['ids']])
    from geometry import geometry
    _,y,v,normal=geometry(n)
    proj=(d*normal).sum(1)
    return dict(X=z['X'][z['ids']],y=y,x=proj,d=np.linalg.norm(d,axis=1),
                masks=z['mask'],frame=v[:,0])

def location_fit(train,b):
    def group(a):
        use=a['masks']['klt']
        s=predict(a['X'][use],b)
        return a['y'][use],a['x'][use],a['d'][use],s
    parts=[group(a)for a in train]
    def loss(p):
        gain,radius=np.exp(p)
        return np.mean([np.mean(nll(y-gain*x/np.hypot(1.,d/radius),s,b[-1]))for y,x,d,s in parts])
    result=minimize(loss,[0.,0.],method='BFGS',options={'gtol':1e-8})
    assert result.success or np.linalg.norm(result.jac)<1.e-6
    return np.exp(result.x)
def run():
    data={n:labels(n)for n in forests}
    out=[];models={}
    for n,z in data.items():
        b=np.load('fits/'+n+'-after.npz')['full_cross']
        gain,radius=location_fit([a for k,a in data.items() if k!=n],b)
        models[n]=np.array([gain,radius])
        for branch,mask in z['masks'].items():
            s=predict(z['X'][mask],b)
            y=z['y'][mask]
            w=gain/np.hypot(1.,z['d'][mask]/radius)
            e=y-w*z['x'][mask]
            base=nll(y,s,b[-1])
            r=dist_stats(n,'location','cross',branch,e,s,b[-1],z['frame'][mask],base)
            out.append(dict(route=n,branch=branch,slope=gain,radius=radius,cap=gain*radius,N=len(y),
                     mae=np.mean(abs(y)),new=np.mean(abs(e)),nll_gain=r['gain'],lo=r['lo'],hi=r['hi'],
                     bad=(abs(y)>1).sum(),corrected_bad=(abs(e)>1).sum()))
    np.savez('fits/location',**models)
    save('location',out)
    z=np.genfromtxt('inputs/grove.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
    out=[]
    for scene in ('Grove2','Grove3'):
        v=z[(z['scene']==scene)&(z['accepted']==1)]
        images=[cv2.imread('inputs/'+scene+str(i)+'.png',0)for i in [0,1]]
        rows=np.column_stack([v[k]for k in ('x','y','x','y','vx','vy')])
        d,k=vector(sample(*images,rows))
        e=np.column_stack([v['dx'],v['dy']])
        u=np.mean([correction(d,p)for p in models.values()],axis=0)
        for tag,x in [('base',e),('direct',e-d),('bounded',e-u)]:
            v1=np.linalg.norm(x,axis=1)
            out.append(dict(route=scene,mode=tag,N=len(v1),mae=v1.mean(),median=np.median(v1),bad=(v1>1).sum()))
    save('location_grove',out)
if __name__=='__main__':run()
