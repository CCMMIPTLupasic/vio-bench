from validate_ct import *
from clock_model import delay,retime
for n in ('ponds','sand','m3ed'):
    ref=np.load(Path(os.environ['TWIG_OLD'])/'inputs'/f'{n}-ref.npz')
    archive=Path(os.environ['TWIG_FACTORS'])
    o=np.load(f'inputs/{n}-obs.npz')
    h=np.load(archive/f'sensitivity/{n}-online.npz')
    s=ref['stamps'];w=o['rates'][:len(s)];t=ref['pre'][:,0]
    trace=delay(t,s,w,np.load(archive/f'optical/{n}.npz')['pnp'][:,:3])[:,0]
    st,w,acc=retime(t,s,w,ref['acc'],trace)
    print(n,t.shape,h['init'].shape)
    np.savez_compressed('inputs/'+n+'-klt',gt=ref['gt'],st=st,w=w,acc=acc,corr=np.load(archive/f'bias_obs/{n}-online.npy'),init=h['init'],base=h['base'])
