from summary import *
def report(n):
    rows=read('gaps/'+n)
    data={k:np.array([float(r[k])for r in rows])for k in rows[0] if k!='route'}
    ok=np.isfinite(data['pre'])
    groups={'all':ok,'few':ok&(data['tracks']<20),'many':ok&(data['tracks']>=20),'slow':ok&(data['speed']<.5),'moving':ok&(data['speed']>=.5)}
    if n=='sand':
        for k in range(0,160,10):groups['sec'+str(k)]=ok&(data['time']>=k)&(data['time']<k+10)
    out=[]
    for group,mask in groups.items():
        if not mask.sum(): continue
        r=dict(route=n,group=group,n=mask.sum(),pre=data['pre'][mask].sum(),pre_abs=abs(data['pre'][mask]).sum())
        for tag in ['fix','soft','epi','gyro','existing']:
            m=mask&np.isfinite(data[tag]);x=data[tag][m]
            r[tag+'_n']=int(m.sum());r[tag+'_pre']=data['pre'][m].sum();r[tag+'_signed']=x.sum()
            r[tag+'_total']=x.sum()+data['pre'][mask&~m].sum()
            r[tag+'_rmse']=np.sqrt(np.mean(x*x))/.12 if len(x) else np.nan
        out.append(r)
        if n=='sand' or group=='all':
            print(n,group,r['n'],np.round([r[k]for k in ('pre','fix_n','fix_total','soft_total','epi_total','gyro_total','existing_total')],3))
    return out
if __name__=='__main__':save('missing.csv',sum(map(report,ROUTES[:4]),[]))
