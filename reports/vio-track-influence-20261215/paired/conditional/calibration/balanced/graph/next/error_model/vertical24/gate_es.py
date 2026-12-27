"""Attenuate a dynamic observer when the sensor and geometry are weakly informative."""
from es_validate import *
from dataclasses import replace
round_es=dict(params)['round']

def gate_inputs(a,z):
    t=z['t'];s=a['stamps']
    # Previous 3 seconds of high-frequency acceleration changes, converted to
    # a robust average in m/s². Do not look ahead to later parts of the trip.
    ids=s.searchsorted(t,'right');begin=s.searchsorted(t-3.,'right')
    amp=norm(np.diff(a['acc'],axis=0))
    c=np.r_[0.,0.,np.cumsum(np.minimum(5.,amp))]
    vibration=(c[ids]-c[begin])/np.maximum(1,ids-begin)
    p=a['post'][:,1:4];old=t.searchsorted(t-5.)
    speed=(z['L']-z['L'][old])/np.maximum(.001,t-t[old])
    # Motion excitation measured by the visual chord, including speed changes.
    b=t.searchsorted(t-.75);v=(p-p[b])/np.maximum(.001,t-t[b])[:,None]
    dv=norm(v-v[b])/np.maximum(.001,t-t[b])
    return speed,vibration,dv
def weights(z,c,d,f,b):
    v,n,a=f
    if c=='all':return np.ones(len(v))
    if c=='half':return np.full(len(v),.5)
    def slow(v0):return v**2/(v**2+v0**2)
    def trust(n0):return 1./(1.+(n/n0)**2)
    if c=='vibration':return trust(1.)
    if c=='speed':return slow(.8)
    if c=='motion':return slow(.8)*trust(1.)
    if c=='jerk':return trust(1.)/(1.+(a/.5)**2)
    if c=='mild':return slow(.5)*trust(2.)
    if c=='bias':return 1./(1.+(norm(b[:,3:6])/.002)**2)
    if c=='agreement':return 1./(1.+(norm(d)/.01)**2)
    if c=='strong':return slow(.8)*trust(1.)/(1.+(norm(d)/.02)**2)
    raise ValueError(c)
def candidates(a,full=True):
    z=prep(a);f=gate_inputs(a,z)
    d0=parameters('half').delta(z)
    yield 'current',a['y']
    yield 'locked',rotate(a['post'],d0)
    choices=[('round',round_es),('short',replace(round_es,span=5.))]
    if full:choices+=[('middle',replace(round_es,span=6.5)),('robust',replace(round_es,sigma=.006,robust=1.5))]
    for tag,cfg in choices:
        d,b=predict_es(a,z,cfg)
        modes=['all','motion','speed','vibration','strong','mild','agreement','bias','jerk','half'] if full else ['all','motion','strong']
        for k in modes:
            w=weights(z,k,d-d0,f,b)
            yield tag+'-'+k,rotate(a['post'],d0+w[:,None]*(d-d0))
def complete(a,y):
    o=clipped(observations(a,y))
    h,_=history(a,o,Options(unc=2.),nlag=4)
    return aggregate(y,h,4)
def screen(a,full=True):
    rows=[]
    for tag,y in candidates(a,full):
        rows.append(evaluate(a,y,tag))
        if tag!='current':rows.append(evaluate(a,complete(a,y),tag+'-joint'))
    return rows
def run():
    rows=[]
    for v in ['main','wide','recentB','wideB','recentA']:
        for n in routes:
            a=load(n,v)
            rows.extend(screen(a))
            write('gated.csv',rows)
            print(v,n,flush=True)
if __name__=='__main__':run()
