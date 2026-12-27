import sys
from stats_more import *
from launch import series
def summarize(files,tag):
    a=sum([read(s+'/'+f) for f in files for s in series],[])
    b=[r for r in a if r['method']=='repeat']
    assert len(b)==34
    rows=[]
    for group in ('car','spot','car_fresh','spot_fresh','car_full','spot_full',*names):
        for mode in dict.fromkeys(r['method'] for r in a if r['method']!='repeat'):
            vals=[]
            for base in b:
                n=base['route'];s=base['series'];platform='spot' if n.startswith('spot') else 'car'
                if not(group in (platform,n) or (group==platform+'_fresh' and s.startswith('fresh')) or (group==platform+'_full' and base['frames']=='84')):continue
                item=next(r for r in a if r['route']==n and r['series']==s and r['method']==mode)
                assert base['frames']==item['frames']
                vals.append([100*(1-float(item[k])/float(base[k])) for k in ('ape','rpe','sim3')])
            v=np.array(vals);med=np.median(v,axis=0)
            rows.append(dict(group=group,method=mode,N=len(v),wins=sum(v[:,0]>0),gain=med[0],rpe=med[1],sim3=med[2],worst=v[:,0].min(),best=v[:,0].max()))
            if group in ('car','spot','car_fresh','m3ed'):print(group,mode,len(v),sum(v[:,0]>0),np.round(med,3))
    save(tag+'_raw',a);save(tag+'_summary',rows)
    print('unconverged',[(x['route'],x['series'],x['method'])for x in a if float(x['step'])>=1.e-5])
if __name__=='__main__':summarize(['graph_results']+sys.argv[1:],'comp')
