from night import *
def replicate(seed):
    a=inputs('hall_night')
    rng=np.random.default_rng(seed)
    fn=ac.solve
    def random_sample(p,gyro,rows,K,T,gain,st,noise,weights,**kwargs):
        frame=np.searchsorted(a[0]['t'],p[0,0])
        b,w=masks(frame,rows);size=len(rows)-(b|w).sum()
        if size<noise.min_tracks:return np.zeros(2),kwargs['variance']
        if size<len(rows):rows=rows[np.sort(rng.choice(len(rows),size=size,replace=False))]
        wt=joint_packet._ray_weights(rows,K,noise.ray_power)
        return fn(p,gyro,rows,K,T,gain,st,noise,wt,**kwargs)
    with patch.object(ac,'solve',random_sample):
        p,h=trial(a,'old',.5)
    _,v=independent(dict(live=p,gt=a[0]['gt'],lever=np.zeros(3)),p)
    return dict(seed=seed,ape=v,accepted=h[:,13].sum(),med=np.median(h[:55,6]))
if __name__=='__main__':
    save('placebo',[replicate(i)for i in range(32)])
