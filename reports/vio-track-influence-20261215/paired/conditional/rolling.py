"""Recompute the temporary online correction from the same graph as the current pose."""
import numpy as np
from analyze import here,measure,CASES,read_poses,write_csv
import io,zipfile,sys

def stream_offsets(z,trigger,frames,tail=False):
    # z[h][i] is the cumulative output produced using the gradient h pairs back.
    # Convert it to that pair's two increments, valid at this trigger, and
    # sum across ages within one window, not across unrelated linearizations.
    dz=np.diff(z,axis=1,prepend=np.zeros((len(z),1,3)))
    output=np.zeros_like(z[0])
    cuts=np.r_[0,np.flatnonzero(np.diff(trigger))+1,len(trigger)]
    start=frames[0]
    carry=np.zeros(3)
    for a,b in zip(cuts[:-1],cuts[1:]):
        if a==0:continue
        if b-a<2:
            output[a]=output[a-1]
            continue
        if b-a!=2:raise ValueError("unexpected stream cadence")
        packets=dz[:,a:b,:].copy()
        for level in range(1,len(z)):
            packets[level,frames[a:b]-2*level<=start]=0.
        output[a:b]=carry+packets[1:].sum(axis=(0,1))+np.cumsum(packets[0],axis=0)
        if tail:carry+=packets[-1].sum(axis=0)
    return output

def run(filename):
    rows=[]
    with zipfile.ZipFile(filename) as z:
        for path in z.namelist():
            if not path.endswith('conditional.npz'):continue
            ds=path.split('/')[1].split('-')[0]
            print(ds)
            with np.load(here.parents[2]/'vio-window-study-20261212'/(ds+'.npz')) as file:gt,lever=file['gt'],file['lever']
            p=read_poses(z,path[:-len('conditional.npz')])
            base=measure(p,gt,lever)
            print('base',*[round(base[k],5) for k in ('ape_m','mean_2s')])
            trigger=p[:,8].astype(int)
            frames=np.arange(trigger[-1]-len(p)+1,trigger[-1]+1)
            with np.load(io.BytesIO(z.read(path))) as o:
                for key in ('unit-fixed','pixel-fixed','pooled-fixed','unit-schur','pixel-schur','pooled-schur'):
                    arr=np.stack([o[key+s] for s in ('','-delay2','-delay4','-delay6')])
                    shown=[]
                    for count in (1,4):
                        for tail in ([False] if count==1 else [False,True]):
                            corr=stream_offsets(arr[:count],trigger,frames,tail)
                            x=p.copy()
                            x[:,1:4]+=corr
                            vals=measure(x,gt,lever)
                            shown.append([round(vals[k],5) for k in ('ape_m','mean_2s')])
                            rows.append(dict(ds=ds,variant=key,pairs=count,settle=tail,**vals))
                    print(key,shown)
    write_csv(here/'rolling.csv',rows)
if __name__=='__main__':run(here/sys.argv[1])
