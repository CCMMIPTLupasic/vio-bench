from replay import *
from stats import save
from concurrent.futures import ProcessPoolExecutor
def task(n):
    with np.load('data/'+n+'.npz') as a:
        x={k:a[k] for k in ('T','K','stamps','rates','acc','gt','lever','live')}
        src=a['obs']
        x.update({k[5:]:a[k] for k in a.files if k.startswith('main_')})
        obs={k:src[i:j].astype(float) for k,i,j in zip(a['keys'],a['cuts'][:-1],a['cuts'][1:])}
    tuning=streaming.StreamTuning(**run_online.stream_tuning('balanced-observer'))
    updates={}
    for end,m in x['edges'][tuning.bias_warmup-1::10]:
        if m>=10:
            b=x['pairs'][:m]
            updates[x['native'][end,0]]=motion_bias.fit_bias(b[:,0],b[:,1:])
    out=[]
    for mode in ['base','bias_only','no_klt','zero_bias','raw_gyro']:
        cv2.setRNGSeed(0)
        s=streaming.PoseStream(x['T'],x['K'],x['stamps'],x['rates'],x['acc'],tuning=tuning)
        def getbias(native,image):
            if mode=='no_klt':return None
            b=updates.get(native[0])
            return np.zeros(3) if b is not None and mode in ('zero_bias','raw_gyro') else b
        s.course._observe=getbias
        y=[]
        for i,v in enumerate(x['native']):
            if v[0]>x['at'][-1]:break
            y.extend(s.push(v,x['projected'][i],None,lambda:obs[i-2] if mode in ('base','zero_bias') else None))
        p=publish(x,np.asarray(y))
        if mode=='base':np.testing.assert_allclose(p,x['live'],rtol=0.,atol=1.e-6)
        r=score(x,p);k,e=independent(x,p)
        assert k==r['paired'] and abs(e-r['ape'])<1.e-6
        print(n,mode,round(e,4),flush=True)
        out.append(dict(route=n,mode=mode,updates=s.course.count,**r))
        save(n+'-roles',out)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(3)as pool:save('roles',sum(pool.map(task,['garden','park','m3ed','summer','winter','rosario']),[]))
