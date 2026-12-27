"""Audit primary and transfer experiments separately. Reuse an identical translation stream."""
from audit import read,d,measure,endpoint,write,RESTART
from scipy.spatial.transform import Rotation
import numpy as np
import sys
CASES=['m3ed','garden','park','rosario','summer','winter','grass1','grass2','rough','sand','ponds']
METHODS=['balanced','singleNormalized','singleGuard','dualGuard']
def pairwise(out,ds,a,aa,b,bb):
    A=out[ds,a,aa];B=out[ds,b,bb]
    np.testing.assert_array_equal(A[:,[0,8]],B[:,[0,8]])
    gt=out[ds,'ref','gt'];lever=out[ds,'ref','lever']
    p=endpoint(A[:,:8],B[:,:8])
    k=measure(p,gt,lever)
    return dict(ds=ds,A=a,from_a=aa,B=b,from_b=bb,n=len(p),ape_m=k['ape_m'],length_mm=k['mean_2s']*1000)
def main(name):
    rows,_,out,fail=read(d/name,True)
    R={(r['ds'],r['variant']):r for r in rows}
    keys=[ds for ds in CASES+['sandCal','pondsCal','sandNoise','pondsNoise','sandRolling','pondsRolling','m3edRolling'] if (ds,'balanced') in R]
    keys+=sorted(set(ds for ds,k in R if ds.startswith('warm')))
    main=[];ctrl=[];joined=[]
    for ds in keys:
        b=R[ds,'balanced']
        for k in METHODS:
            if (ds,k) not in R:continue
            u=R[ds,k]
            main.append(dict(ds=ds,variant=k,n=u['n'],paired=u['paired'],ape_m=u['ape_m'],gain_pct=100*(1-u['ape_m']/b['ape_m']),length_mm=u['length_mm'],gain_mm=b['length_mm']-u['length_mm'],active=u['activated'],fps=u['fps'],required=u['hz'],ratio=u['fps']/u['hz'],p95_ms=u['p95_ms'],peak_mib=u['peak_mib']))
            if ds.endswith(('Cal','Noise','Rolling')):
                group=ds[:-3] if ds.endswith('Cal') else ds[:-5]+'Cal'
                if ds.endswith('Rolling'):group='m3ed' if ds=='m3edRolling' else ds[:-7]+'Cal'
                if (group,k) in R:
                    p=out[group,k,'p'];c=out[ds,k,'p']
                    np.testing.assert_array_equal(p[:,[0,8]],c[:,[0,8]])
                    np.testing.assert_array_equal(out[group,'ref','gt'],out[ds,'ref','gt'])
                    span=lambda a:np.linalg.norm(np.diff(a[:,1:4],axis=0),axis=1).sum()
                    g=out[ds,'ref','gt']
                    valid=(g[:,0]>=p[0,0])&(g[:,0]<=p[-1,0])
                    ctrl.append(dict(ds=ds,method=k,ref=group,raw_m=R[group,k]['ape_m'],ape_m=u['ape_m'],raw_mm=R[group,k]['length_mm'],length_mm=u['length_mm'],before_distance_m=span(p),distance_m=span(c),gt_distance_m=span(g[valid])))
        if (ds,'dualGuard') in R:
            for a,typ in [('dualGuard','a'),('dualUnit','a'),('dualShuffle','a'),('singleGuard','p'),('balanced','p')]:
                if (ds,a) in R:joined.append(pairwise(out,ds,a,typ,'dualGuard','b'))
            if (ds,'dualShuffle') in R:
                for bname in ['dualUnit','dualShuffle']:
                    joined.append(pairwise(out,ds,'dualGuard','a',bname,'b'))
    write('overview.csv',main);write('crossed.csv',joined)
    if ctrl:write('camera.csv',ctrl)
    for ds in keys:
        fmt=lambda m:f"{R[ds,m]['ape_m']:.4f}" if (ds,m) in R else '....'
        print(ds,*map(fmt,METHODS))
    if ('warm00Cal','balanced') in R:
        for mode in METHODS:
            if ('warm00Cal',mode) in R:
                print('repacked - original',mode,round(1000*(R['warm00Cal',mode]['ape_m']-R['m3ed',mode]['ape_m']),5),'mm')
    print('total',len(rows),'unscored',len(fail))
if __name__=='__main__':main(sys.argv[1])
