from local_map import *
from pathlib import Path
import os,time,csv
from concurrent.futures import ProcessPoolExecutor
ROUTES=['m3ed','ponds','sand','city']
ROOT=Path(os.environ.get('TWIG_FRAMES','../twig-scale-night-20261221/frames'))
OLD=Path(os.environ.get('TWIG_OLD','../twig-prob-20261221'))
cv2.setNumThreads(1)
def save(file,rows):
    with open(file,'w')as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
def read(file):
    with open(file)as f:return list(csv.DictReader(f))
def load(n):return dict(np.load('inputs/'+n+'.npz'))
def extract(n):
    D=np.load(ROOT/n/'imu.npz')
    r=np.load(OLD/f'inputs/{n}-ref.npz')
    t=r['pre'][:,0];idx=np.arange(0,len(t),8)
    np.testing.assert_allclose(t,D['clock'][:len(t)],atol=1.e-7,rtol=0.)
    K=D['K'];fb=float(D['fb'])
    gyro=np.load(OLD/f'result/{n}-epi.npz')['gyro']
    klt=np.load(OLD/f'result/{n}-compare.npz')['softpoint']
    np.savez_compressed('inputs/'+n+'.npz',idx=idx,t=t,pre=r['pre'],K=K,T=D['T'],fb=fb,gyro=gyro,klt=klt)
    np.savez_compressed('inputs/'+n+'-judge.npz',gt=r['gt'],stamps=r['stamps'],acc=r['acc'])
    engine=stereo();builder=Builder(K,(400,640))
    out=[]
    for i in idx:
        a,b=[cv2.imread(str(ROOT/n/f'{i:05d}-{j}.png'),0) for j in [0,1]]
        depth=stereo_z(engine,a,b,fb)
        grid=builder.build(depth)
        out.append(grid.grid)
    np.savez_compressed('maps/'+n+'.npz',grids=np.stack(out))
    print(n,len(out),np.median([np.count_nonzero(g[:,:,2]) for g in out]),flush=True)
if __name__=='__main__':
    for d in ['inputs','maps']:Path(d).mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2)as pool:list(pool.map(extract,ROUTES))
