from setup_exp import *
from ablate import check
from review import read
for f in ('ablation','coherent','stability'):
    data=read(f)
    assert len(data)=={'ablation':18,'coherent':48,'stability':72}[f]
    for r in data:
        n=r['route'];a=load(n);tag=r['tag']
        p=np.load(out/(n+'-'+tag+'.npz'))['p']
        assert abs(check(n,p,a)['ape']-float(r['ape']))<1e-8
        if tag=='observer':e.validate(p,a['live'])
    print(f,len(data))
for r in read('split'):
    if r['tag']!='restart':continue
    n=r['route'];a=load(n);z=np.load(out/(n+'-restart.npz'))
    for k,target in [('observer','observer'),('p','ape')]:
        p=z[k];idx=np.searchsorted(a['live'][:,0],p[0,0]);warm=np.searchsorted(a['at'],p[0,0])-idx
        assert abs(check(n,p[warm:],{**a,'live':a['live'][idx+warm:]})['ape']-float(r[target]))<1e-8
assert len(read('patch_check'))==24
for n,tag,target in [('summer','direct_klt',.487),('summer','direct_ct',.319),('m3ed','klt1.5',5.966),('m3ed','ct1.5',7.591)]:
    sel=[float(r['absolute']) for r in read('local') if r['route']==n and r['tag']==tag]
    assert abs(np.mean(sel)*100-target)<.00051
print('Restart and local checks passed')
