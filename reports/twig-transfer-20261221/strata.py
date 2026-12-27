from trace_turn import *
def test(n):
    a=np.load('cache/'+n+'.npz')
    groups=[]
    data=[r for r in read('all_steps') if r['route']==n]
    ix=np.array([int(r['idx']) for r in data])
    u=a['base_motion'][ix];t=a['base_t'][ix]
    masks={'all':np.ones_like(u,dtype=bool),'slow':u<.1,'middle':(u>=.1)&(u<.5),'active':u>=.5,'by_gate':u}
    if n=='sand':masks.update(turn=(t>=66.96)&(t<87.),outside=(t<66.96)|(t>=87.))
    for k,m in masks.items():
        if m.sum()==0:continue
        row=dict(route=n,subset=k,n=m.sum())
        for mode in ('base','softpoint','gyro'):
            x=np.array([float(r[mode])for r in data])
            row[mode]=np.sqrt(np.average(x*x,weights=m))
            row[mode+'_sse']=np.sum(m*x*x);row[mode+'_signed']=np.sum(m*x*.12)
        groups.append(row)
    return groups
if __name__=='__main__':
    rows=sum(map(test,ROUTES[:4]),[])
    for key in ['all','slow','middle','active','by_gate']:
        match=[v for v in rows if v['subset']==key]
        s={k:sum(v[k]for v in match) for k in match[0]if k not in ('route','subset')}
        for mode in ('base','softpoint','gyro'):s[mode]=(s[mode+'_sse']/s['n'])**.5
        rows.append(dict(route='pooled',subset=key,**s))
    save('strata.csv',rows)
    for r in rows:
        print(r['route'],r['subset'],round(r['n']),np.round([r[k]for k in ('base','softpoint','gyro','base_signed','softpoint_signed')],4))
