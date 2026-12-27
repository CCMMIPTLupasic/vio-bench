from run import *
def read(f):
    with open(f+'.csv')as stream:return list(csv.DictReader(stream))
prior={(r['route'],r['config'],r['model']):float(r['ape'])for r in read('prior')}
rows=[];ranges=[]
for n in routes:
    z=read(f'ct/{n}-dispersion')
    ranges.append(dict(route=n,**{k:np.median([float(x[k])for x in z])for k in ('n','total','std','all_std','iq','all_iq')}))
    for config in ('repo','shift-0.5','shift+0.5'):
        for m in modes+(['pose-raw','pose-quantile','pose-gauss','pose-moment','used_zero'] if config=='repo' else []):
            f=f'ct/{n}-{config}-{m}'
            r=read(f)[0]
            p=np.load(f+'.npz')
            assert r['model']==m and np.isfinite(p['path']).all()
            if m=='base':base=float(r['ape']);path=p['path'];paired=r['paired']
            if m in ('pose-raw','used_zero'):np.testing.assert_allclose(p['path'],path,atol=1.e-6,rtol=0.)
            np.testing.assert_array_equal(p['path'][:,0],path[:,0])
            assert r['paired']==paired
            v=float(r['ape'])
            if (n,config,m) in prior:assert abs(v-prior[n,config,m])<1.e-6
            rows.append(dict(**r,pct=100*(v/base-1),b=p['theta'][0] if 'theta'in p else '',updates=p['updates'] if 'updates'in p else ''))
assert len(rows)==104
save('results',rows);save('dispersion',ranges)
for m in sorted(set(r['model']for r in rows)):
    r=[a for a in rows if a['model']==m and a['config']=='repo']
    print(m,[round(float(a['ape']),4)for a in r],round(100*np.expm1(np.mean(np.log1p([a['pct']/100 for a in r]))),3))
groups=[]
for f in ['trials','fast','spread']:
    data=read(f)
    for d,w,b,m in sorted(set((float(r['stereo_sd']),float(r.get('width',0)),float(r['bias']),r['support'])for r in data)):
        a=[r for r in data if (float(r['stereo_sd']),float(r.get('width',0)),float(r['bias']),r['support'])==(d,w,b,m)]
        assert len(a)==12 and len(set(r['seed']for r in a))==12
        z=np.array([float(r['b'])for r in a])
        assert np.isfinite(z).all()
        groups.append(dict(dataset=f,sd=d,width=w,bias=b,mode=m,mean=z.mean(),sd_runs=z.std(ddof=1),
                           rms=np.sqrt(np.mean((z-b)**2)),spread=np.mean([float(r['spread'])for r in a])))
        if m=='moment' and d==.5:print(f,w,b,np.round([z.mean(),groups[-1]['rms']],3))
save('groups',groups)
