from stats_more import *
def aggregate():
    data=sum([read(s+'/neighborhood') for s in splits+['fresh','fresh2']],[])
    assert len(data)==34*6
    save('neighborhood_all',data)
    rows=[]
    for s,n in dict.fromkeys((r['series'],r['route'])for r in data):
        block=[r for r in data if r['series']==s and r['route']==n]
        assert len(set((r['observations'],r['frames']) for r in block))==1
        values={r['depth']+'_'+r['neighbors']:float(r['ape']) for r in block}
        counts={r['neighbors']:int(r['shifted']) for r in block}
        row=dict(series=s,route=n,platform='spot' if n.startswith('spot') else 'car',frames=int(block[0]['frames']),obs=int(block[0]['observations']),dense=counts['all'],sparse=counts['seeds'],**values)
        modes=[('base_off','base_all'),('repeat_off','repeat_all'),('repeat_seeds','repeat_all'),('base_off','repeat_off'),('base_all','repeat_all'),('base_off','repeat_all')]
        for old,new in modes:row[new+'_vs_'+old]=100*(1-values[new]/values[old])
        rows.append(row)
    save('neighborhood_ape',rows)
    summary=[]
    for group in ('car','spot','car_full','spot_full','car_fresh','spot_fresh',*names):
        sel=[r for r in rows if group in (r['platform'],r['route']) or (group==r['platform']+'_full' and r['frames']==84) or (group==r['platform']+'_fresh' and r['series'].startswith('fresh'))]
        rate=lambda k:sum(r[k]for r in sel)/sum(r['obs']for r in sel)
        for old,new in modes:
            gain=np.array([r[new+'_vs_'+old]for r in sel])
            summary.append(dict(group=group,old=old,new=new,N=len(gain),wins=sum(gain>0),median=np.median(gain),min=gain.min(),max=gain.max(),dense=rate('dense'),sparse=rate('sparse')))
        print(group,round(rate('dense')*100,1),round(rate('sparse')*100,1),len(sel),[(int(r['wins']),round(float(r['median']),3)) for r in summary[-len(modes):]])
    save('neighborhood_summary',summary)
if __name__=='__main__':aggregate()
