"""Fix activation times to ask if v*omega explains the improvement."""
from estimate import *
from replay import change
from score import score
import sys
def run(v):
    n='winter'
    label=n+'-'+v
    a=load(n,v)
    h=np.load(folder.parent/(label+'-checked.npz'))['h']
    gate=np.load(label+'-guard.npz')
    active=gate['allowed']
    assert np.sum(active)==1
    t=h[active,0][0];end=h[np.where(active)[0][0]+1,0]
    datasets=dict(np.load(label+'-data.npz'))
    plans=dict(np.load(label+'-plans.npz'))
    held=plans['full'].copy()
    held[active,1]+=held[active,2]*np.mean([stats(mask(z,t,key))['speed'] for key,z in datasets.items()])
    held[active,2]=0
    plans['fixed_speed']=held
    rows=[]
    for tag in ['linear','lag','speed','fixed_speed','full']:
        path=gate['path'].copy()
        path[active]=plans[tag][active]
        p,y,used=change(a,h,path,'switch')
        q,tr=score(n,a,p,y)
        if tag=='full':np.testing.assert_allclose(p,gate['p'],atol=2.e-7,rtol=0.)
        obs={}
        for name,z in datasets.items():
            train=mask(z,t,name)
            future=z[(z[:,0]>=t)&(z[:,1]<end)]
            model={'lag':'kd','speed':'kc','full':'kcd','fixed_speed':'kcd','linear':'k'}[tag]
            coeff,_=estimate(train,model,0. if tag=='linear' else 1.e-5)
            if tag=='fixed_speed':
                coeff[1]+=coeff[2]*stats(train)['speed'];coeff[2]=0.
            obs[name+'_mae']=np.mean(abs(np.degrees(future[:,5]-predict(future,coeff))))
            obs[name+'_n']=len(future)
        rows.append(dict(ds=n,variant=v,model=tag,start=t,endtime=end,**q,**obs))
        print(v,tag,round(q['ape'],6),round(q['end'],5),obs,flush=True)
    write(label+'-isolate.csv',rows)
if __name__=='__main__':run(sys.argv[1])
