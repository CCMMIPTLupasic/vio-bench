"""Re-estimate relative clock from scratch at a shifted simulation origin."""
from trials import *
def roll(n,i):
    name=Path('online_starts')/f'{n}-{i}.csv'
    if name.exists():return read(name)[0]
    if i==0:return read(f'sensitivity/{n}-0000.csv')[2]
    stats={}
    def hook(a):
        s=a['stamps'];w=a['rates'];f=a['acc'];t=a['t']
        obs=np.load('optical/'+n+'.npz')['pnp'][-(len(t)-1):,:3]
        lag=delay(t,s,w,obs)[:,0]
        a['stamps'],a['rates'],a['acc']=retime(t,s,w,f,lag)
        stats['clock_ms']=lag[-1]*1000
    row=fresh(n,'online',start=i/32,savepath='',perturb=hook)
    row.update(stats);save(name.with_suffix('.tmp'),[row]);name.with_suffix('.tmp').replace(name)
    return row
if __name__=='__main__':
    Path('online_starts').mkdir(exist_ok=True)
    order=[8,16,24]+[i for i in range(1,25) if i%8]
    save('online_starts.csv',[roll(n,i)for i in order for n in ROUTES])
