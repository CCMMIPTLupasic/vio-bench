import os,sys
from pathlib import Path
import update
BASE=Path.cwd()
sys.path.insert(0,str(update.OLD.absolute()))
from full_est import load,np,packet_features,bank,FB,get_weights,run,score,independent,ProcessPoolExecutor
def replay(n):
    os.chdir(BASE)
    ks={r['model']:float(r['k'])for r in update.read('fusion_summary.csv')if r['route']==n and r['span']=='1'}
    configs={'base':('base',0.),'gyro':('imu',0.),'all':('imu',ks['imu']),'far':('imu_far',ks['imu_far']),'gyro_far':('imu_far',0.)}
    seq={tag:update.apply(n,*p)for tag,p in configs.items()}
    os.chdir(update.OLD)
    a,_,t,_=load(n)
    ref=dict(np.load('inputs/'+n+'-ref.npz'));o=dict(np.load('inputs/'+n+'-obs.npz'))
    groups=np.split(o['rows'],o['cut'][:-1])
    cmp={int(r['seed']):float(r['ape'])for r in update.read('additional.csv')if r['route']==n and r['model']=='continuous' and float(r['start'])==0}
    out=[]
    for tag,us in seq.items():
        h=np.array([packet_features(us[2*l:2*l+3],groups[l],o['K'],o['T'],FB[n])for l in range(len(t)-1)])
        inp=dict(a,poses=us);est=np.clip(bank(inp,h,t)[0][:,-2],-.2,.2)
        for seed in range(421,429):
            z=np.load('features/'+n+(''if seed==421 else str(seed))+'.npz')['z']
            path=run(inp,t,est,get_weights(t,z))
            m=score(ref,path);cnt,v=independent(ref,path)
            assert cnt==m['paired']and abs(m['ape']-v)<1.e-6
            if tag=='base':np.testing.assert_allclose(v,cmp[seed],atol=1.e-7)
            out.append(dict(route=n,model=tag,seed=seed,**m))
        print(n,tag,np.mean([v['ape']for v in out[-8:]]),flush=True)
        update.save(BASE/(n+'-ape.csv'),out)
    os.chdir(BASE);return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:update.save('ape.csv',sum(pool.map(replay,update.ROUTES),[]))
