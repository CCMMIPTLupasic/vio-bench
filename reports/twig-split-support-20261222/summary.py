from validate_ct import *
def read(f):
    with open(f+'.csv')as stream:return list(csv.DictReader(stream))
prior={(r['route'],r['config'],r['model']):float(r['ape'])for r in read('prior')}
methods=['base','shrink','all_soft','rest_soft','random_soft','strata_soft','used_soft','pred_soft','both_soft',
         'rank_soft','latentrank_soft','latentstrata_soft','latentall_soft','latentused_soft','all_b','latentall_b','move-base','move-shrink']
steps=[f'jump{x}{v}'for x in ('1@','','2@')for v in ('-0.5','+0.5')]
rows=[]
for n in routes:
    a=load(n);clock=a['native'][:,0];end=a['at'][-1]
    ref=np.load(f'ct/{n}-repo-base.npz')['path']
    for config in ['repo','shift-0.5','shift+0.5',*steps]:
        if config=='repo':models=methods+['change','compete']+[f'random{i}_soft'for i in range(1,5)]
        elif config.startswith('shift'):models=methods
        elif '@' in config:models=['base','change']
        else:models=['base','change','compete','all_soft']
        for m in models:
            path=f'ct/{n}-{config}-{m}'
            r=read(path)[0]
            z=np.load(path+'.npz');p=z['path']
            np.testing.assert_array_equal(p[:,0],ref[:,0])
            assert np.isfinite(p).all()
            assert r['model']==m and r['config']==config and r['route']==n
            v=float(r['ape'])
            if m=='base':base=v;cnt=int(r['paired'])
            assert int(r['paired'])==cnt
            if (n,config,m) in prior:assert abs(v-prior[n,config,m])<1.e-6
            record={k:r[k]for k in ('route','model','config','poses','paired','ape','p95','along10','across10')}
            record.update(pct=100*(v/base-1),estimate='',slope='',updates='',mean_abs_q='',final_change='',prefix='',delta_error='')
            if 'trace'in z:
                hist=z['trace']
                assert np.isfinite(hist).all()
                if m=='rest_soft':assert np.all(hist[:,8]==0)
                if m=='used_soft':assert np.array_equal(hist[:,8],hist[:,6])
                record.update(estimate=z['theta'][0],slope=z['theta'][1],updates=int(z['updates']),mean_abs_q=np.mean(abs(hist[:,1])))
                if config.startswith('shift'):
                    b=np.load(f'ct/{n}-repo-{m}.npz')['theta'][0]
                    record['delta_error']=z['theta'][0]-b-float(config[5:])
            if 'q' in z:record['final_change']=float(z['q'])
            if config.startswith('jump'):
                mid=clock[0]+(int(config[4])/3)*(end-clock[0]) if '@' in config else .5*(clock[0]+end)
                clean=np.load(f'ct/{n}-repo-{m}.npz')['path']
                mask=a['at']<mid
                np.testing.assert_array_equal(p[mask],clean[mask])
                record['prefix']=mask.sum()
            rows.append(record)
save('results',rows)
for m in models+['compete','shrink']+methods[2:]:
    r=[a for a in rows if a['model']==m and a['config']=='repo']
    x=[a for a in rows if a['model']==m and a['config'].startswith('jump')]
    gain=lambda seq:round(100*np.expm1(np.mean(np.log1p([a['pct']/100 for a in seq]))),2)
    print(m,[round(float(a['ape']),4)for a in r],gain(r),len(x),sum(a['pct']<0 for a in x),gain(x)if x else '')
for n in routes:
    r=[a for a in rows if a['route']==n and a['model']=='change' and a['config'].startswith('jump')]
    print(n,[(a['config'],round(a['pct'],1),round(a['final_change'],3))for a in r])
for f in ['synthetic','synthetic_latent','nonzero']:
    z=read(f)
    for bias in [0.] if f!='nonzero' else [-.5,.5]:
        for m in ['full','large','rank','random']:
            y=[float(a['b']) for a in z if float(a.get('truth',0.))==bias and float(a['flow_sd'])==.7 and float(a['stereo_sd'])==.5 and a['support']==m]
            assert len(y)==12
            print(f,m,bias,np.round([np.mean(y),np.std(y),np.sqrt(np.mean((np.array(y)-bias)**2))],4))
print(len(rows),'verified')
