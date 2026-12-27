"""Exploratory comparison to fixed delays learned without the target references."""
from reproduce import *
from signals import save,CAL
import fresh_run
from clocks import FIX
from contextlib import redirect_stdout
import io
def estimate(n):
    a=observations(n)
    return delay(a['t'],a['stamps'],a['rates'],np.load(f'optical/{n}.npz')['pnp'][:,:3])[:,0]
def run():
    cal=[estimate(k)[-1] for k in CAL]
    print('CAL',np.array(cal)*1e3,flush=True)
    med=np.median(cal)
    other=np.median([estimate(k)[-1] for k in SPOT])
    answers=[]
    for n in FOUR+SPOT+['easy2','road1','plaza']:
        seq=estimate(n)
        a=observations(n);t=a['t']
        locked=seq.copy();k=np.searchsorted(t,t[0]+10)
        locked[k:]=seq[k]
        const=other if n not in SPOT else estimate(SPOT[1-SPOT.index(n)])[-1]
        if n in NEW:fresh_run.FRAMES=Path('external/frames')
        fresh_run.data=observations
        v=read(f'held/{n}.csv' if n in NEW else f'sensitivity/{n}-0000.csv')
        row=next(x for x in v if x['model']=='online')
        ref=next(x for x in v if x['model']in ('base','raw'))
        fx=next(x for x in v if x['model']in ('image','prior'))
        out=[]
        for tag,d in [('zero',0),('original_fix',FIX),('median',med),('spotref',const),('lock10',locked[-1]),('online',seq[-1])]:
            def change(b):b['stamps'],b['rates'],b['acc']=retime(t,b['stamps'],b['rates'],b['acc'],locked)
            if tag in ('zero','online','original_fix'):r={'zero':ref,'online':row,'original_fix':fx}[tag]
            else:
                with redirect_stdout(io.StringIO()):
                    r=fresh_run.fresh(n,tag,d if tag!='lock10'else 0.,savepath='',perturb=(change if tag=='lock10'else None))
            assert int(r['paired'])==int(row['paired'])
            out.append(dict(route=n,model=tag,end_ms=1.e3*d,ape=float(r['ape']),base=float(ref['ape']),pct=100*(float(r['ape'])/float(ref['ape'])-1),vs_online=100*(float(r['ape'])/float(row['ape'])-1),paired=r['paired']))
        print(n,np.round([z['ape']for z in out],4),np.round([z['end_ms']for z in out],2),flush=True)
        answers+=out
    save('transfer.csv',answers)
if __name__=='__main__':run()
