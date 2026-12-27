from overview import *
def process():
    dirs.append('confirm') if 'confirm' not in dirs else None
    r=data('diagnosis');u=data('uncertain');b=data('shared');v=data('results');controls=data('sign')
    out=[]
    for a in r:
        if a['method']!='age':continue
        n=a['route'];split=a['split']
        row=dict(split=split,route=n,platform='spot' if n.startswith('spot')else 'car',poses=int(a['frames']))
        for records,methods in [(v,['klt','age','lag','normal','shift','handoff','half','matched']),
                          (r,['shift_warm','lag_warm','oracle_bridge','oracle_bridge_same']),
                          (u,['depth','depth_lag','depth_shift','narrow','wide']),
                          (controls,['reversed','shuffled']),(b,['per_obs','shared','shared_lag','shared_shift','shared_flat'])]:
            for key in methods:
                item=next(z for z in records if z['method']==key and z['route']==n and z['split']==split)
                assert int(item['frames'])==row['poses']
                row[key]=float(item['ape'])
        out.append(row)
    from stats import save
    save('all_ape',out)
    return out
def summarize(out):
    from stats import save
    rows=[]
    for ref,methods in [('klt',['age','shared']),('age',['lag','normal','shift','handoff','half','matched','lag_warm','shift_warm','oracle_bridge','depth','narrow','wide','per_obs','shared','shared_lag','shared_shift']),('shared',['shared_lag','shared_shift','shared_flat','reversed','shuffled']),('shuffled',['shared_shift']),('reversed',['shared_shift']),('per_obs',['shared']),('depth',['depth_lag','depth_shift'])]:
        for k in methods:
            for platform in ['car','spot','both']:
                for subset in ['all','complete','confirm','before']:
                    r=[x for x in out if (x['platform']==platform or platform=='both') and (subset=='all' or subset=='complete' and x['poses']==84 or subset=='confirm' and x['split']=='confirm' or subset=='before' and x['split']!='confirm')]
                    gains=100*np.array([1-x[k]/x[ref] for x in r])
                    rows.append(dict(base=ref,method=k,platform=platform,subset=subset,N=len(r),wins=(gains>0).sum(),median_pct=np.median(gains),min_pct=gains.min(),max_pct=gains.max()))
    save('effects',rows)
if __name__=='__main__':summarize(process())
