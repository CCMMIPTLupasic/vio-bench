"""Diagnostic association with large errors in optimized depth on points with a local estimate."""
from depth import *
from scipy.stats import rankdata
def auc(x,y):
    p=y.sum()
    return ((rankdata(x)[y]).sum()-p*(p+1)/2)/(p*(len(y)-p)) if 0<p<len(y) else np.nan
def main():
    a=dict(np.load('points.npz'));b=dict(np.load('joint_points.npz'))
    rows=[]
    for group in ('all','car','spot',*names):
        spot=np.char.startswith(a['route'],'spot')
        q=dict(all=np.ones(len(spot),bool),car=~spot,spot=spot).get(group,a['route']==group)
        mask=q&np.isfinite(a['ref']+b['shared']+a['raw'])&(a['stereo']>0)&(a['raw']>0)
        ref=a['ref'][mask];local=a['raw'][mask];st=a['stereo'][mask];shared=b['shared'][mask]
        for m,v,control in [('shared',shared,st),('stereo',st,shared)]:
            gap=np.abs(np.log(local/v))
            err=np.abs(ref/v-1)
            bad=err>.20
            for key,sel in [('all',err>=0),('agree',gap<=np.log(1.2)),('disagree',gap>np.log(1.2))]:
                rows.append(dict(group=group,method=m,subset=key,N=sel.sum(),bad=int(bad[sel].sum()),risk=bad[sel].mean(),auc=auc(gap[sel],bad[sel]),
                                 control_auc=auc(np.abs(np.log(control[sel]/v[sel])),bad[sel])))
    save('agreement',rows)
if __name__=='__main__':main()
