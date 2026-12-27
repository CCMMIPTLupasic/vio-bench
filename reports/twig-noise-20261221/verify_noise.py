from compare_noise import *
from scipy.stats import norm,laplace,t
a=read('ape.csv');b=read('control.csv')
assert len(a)==42 and len(b)==21
routes=sorted(set(x['route'] for x in a))
assert len(routes)==7
def score(n,key):return float(next(x['ape'] for x in a+b if x['route']==n and x['model']==key))
for n in routes:
    assert len(set((x['poses'],x['paired']) for x in a+b if x['route']==n))==1
    assert abs(score(n,'L20')-score(n,'Lboth'))<.001
assert sum(int(x['paired']) for x in a if x['model']=='base')==8156
for k in ['N','L','T','T4']:
    q=np.linspace(-10,10,99);ref={'N':norm,'L':laplace,'T':t(2.5),'T4':t(2.5)}[k]
    np.testing.assert_allclose(likelihood(k,q,0,1,2.5),-ref.logpdf(q),atol=1e-10)
r=read('routes.csv')
for name in ['KLT','disp','rotation','velocity','innovation','rotation_post','velocity_post']:
    q=[x for x in r if x['group']==name]
    print(name,len(q),'L better than N',sum(float(x['N_minus_L'])>0 for x in q),'L wins',sum(x['win']=='L' for x in q))
    assert len(q)==(4 if name=='disp' else 7)
for n in routes:
    P=np.load('samples/'+n+'-pixels.npy')
    assert np.isfinite(P).all()
    z=np.load('samples/'+n+'-noise.npz')
    for key in z.files:assert np.isfinite(z[key]).all()
print('checked',len(a+b),'trajectories and',len(read('folds.csv')),'folds')
