from stats_more import *
from pathlib import Path
def main(fresh=True):
    rows=[];gains=[]
    for s in splits+(['fresh','fresh2'] if fresh else []):
        records=(read(s+'/out')+read(s+'/extra')+read(s+'/duplicate')) if s in splits else read(s+'/fresh')
        for n in dict.fromkeys(v['route'] for v in records):
            r={x['method']:x for x in records if x['route']==n}
            assert len(set(v['frames'] for v in r.values()))==1
            base=dict(route=n,series=s,frames=int(r['base']['frames']),platform='spot' if n.startswith('spot') else 'car')
            vals={k:float(r[k]['ape']) for k in ('base','repeat','each','repeat_split','duplicate')}
            for b,m in [('base','repeat'),('base','each'),('base','repeat_split'),('repeat','repeat_split'),('base','duplicate'),('duplicate','repeat')]:
                k=m+'_vs_'+b
                base[k]=100*(1-vals[m]/vals[b])
                for field in ('sim3','rpe'):
                    base[field+'_'+k]=100*(1-float(r[m][field])/float(r[b][field]))
                base['scale_'+k]=abs(float(r[m]['rescale'])-1)<abs(float(r[b]['rescale'])-1)
            rows.append(dict(**base,**vals))
    save('stereo_ape',rows)
    for series in ['original','new','combined']:
        for group in ('all','car','spot','car_full','spot_full',*names):
            sel=[r for r in rows if (group in ('all',r['platform'],r['route']) or (group==r['platform']+'_full' and r['frames']==84)) and (series=='combined' or (r['series'] in splits)==(series=='original'))]
            if not sel:continue
            for k in ('repeat_vs_base','each_vs_base','repeat_split_vs_base','repeat_split_vs_repeat','duplicate_vs_base','repeat_vs_duplicate'):
                a=np.array([r[k] for r in sel])
                med=lambda field:np.median([r[field+'_'+k] for r in sel])
                gains.append(dict(series=series,group=group,comparison=k,N=len(a),wins=sum(a>0),median=np.median(a),worst=a.min(),best=a.max(),median_rpe=med('rpe'),median_sim3=med('sim3'),scale_wins=sum(r['scale_'+k]for r in sel)))
                if group in ('car','spot','car_full'):print(series,group,k,len(a),sum(a>0),np.round([np.median(a),a.min(),a.max(),med('rpe'),med('sim3')],3))
    save('stereo_changes',gains)
if __name__=='__main__':main()
