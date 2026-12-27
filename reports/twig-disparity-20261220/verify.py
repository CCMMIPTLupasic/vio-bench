from experiment_offset import *
for n in runs:
    a=load(n);z=sequence(n)
    assert np.diff(z[:,0]).max()<1.
    np.testing.assert_allclose(z[:len(a['post'][2::2]),0],a['post'][2::2,0],atol=1.e-8,rtol=0.)
    for f in ('trial','check','control','polarity'):
        for r in csv.DictReader(open(f+'.csv')):
            if r['route']!=n:continue
            y=np.load(root/'runs'/(n+'-'+r['tag']+'.npz'))
            k,u=independent(a,y['p'])
            assert k==int(r['paired']) and abs(u-float(r['ape']))<1e-8
            if r['tag']=='soft':
                np.testing.assert_allclose(filter_trace(z,configs['soft']),y['trace'],rtol=0.,atol=1e-10)
            if r['tag']=='observer':e.validate(y['p'],a['live'])
    print(n,'ok',flush=True)
