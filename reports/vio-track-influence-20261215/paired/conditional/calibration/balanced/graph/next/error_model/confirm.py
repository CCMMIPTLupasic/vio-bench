from angular import *
from tools.native_joint.turn_gain import TurnGain
from run_stream import replay
from score import score
def fit(x,y):
 b=np.median(y);k=0.
 for _ in range(6):
    res=y-b-x*k
    sd=max(1.e-3,1.4826*np.median(abs(res)))
    w=1/np.sqrt(1+(res/(1.5*sd))**2)
    xm=(w*x).sum()/w.sum();ym=(w*y).sum()/w.sum()
    info=(w*(x-xm)**2).sum()+(sd/.03)**2
    k=(w*(x-xm)*(y-ym)).sum()/info
    b=ym-k*xm
 return k,sd/np.sqrt(info)
def pnpdata(n,area='all',way='forward'):
 rows=[r for r in csv.DictReader(open(here/('klt-'+n+'.csv'))) if r['area']==area and r['direction']==way]
 return np.array([[float(r[k]) for k in ('t','gy','vy')] for r in rows])
def confirm(k,m,s):
 return bool(k and abs(k-m)<abs(m) and abs(m)>3*s)
def predict(n,a,area='all',way='forward'):
 z=pnpdata(n,area,way)
 h=np.load(root/(n+'-main-combined.npz'))['h']
 for row in h:
    pre=z[z[:,0]<row[0]-1.e-5]
    slope,sd=fit(pre[:,1],pre[:,2]-pre[:,1]) if len(pre)>=10 else (0.,1.)
    yield row[0],slope,sd
def simulate(n,a,tag,area='all',way='forward'):
 orig=TurnGain.update
 seq=iter(predict(n,a,area,way))
 def update(self):
    orig(self)
    time,m,s=next(seq)
    assert abs(time-(self.last-a['native'][0,0]))<1.e-5
    k=self.gain
    if not confirm(k,m,s):self.gain=0.
    elif tag=='pnp':self.gain=m
    elif tag=='half':self.gain=.5*(k+m)
    elif tag=='lower':self.gain=min(k,m,key=abs)
 TurnGain.update=update
 try:
    return replay(a,'balanced-turn')
 finally:TurnGain.update=orig
if __name__=='__main__':
 n='rosario'
 results=[]
 for mode in ('main','wide'):
    a=load(n,mode)
    for way,area,tag in [('forward','all','check'),('forward','all','pnp'),('forward','all','half'),('reverse','all','half'),('forward','centre','half'),('forward','rim','half')]:
        p,y,h=simulate(n,a,tag,area,way);r,_=score(n,a,p,y)
        print(mode,way,area,tag,*np.round([r[k] for k in ['ape','end','vector10','step10']],4),flush=True)
        results.append(dict(mode=mode,way=way,area=area,tag=tag,**r))
 save('pnp.csv',results)
