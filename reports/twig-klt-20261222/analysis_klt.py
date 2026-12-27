from trials_klt import *
def headings(n):
    w=Replay(n,[421]);z=dict(np.load('signals/'+n+'.npz'))
    gt=w.ref['gt'];F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
    st=w.ref['stamps'];t=w.b[:,0];use=(st>=max(t[0],gt[0,0]))&(st<=min(t[-1],gt[-1,0]))
    u=unit(F(st[use]).apply(w.ref['acc'][use]).mean(0))
    G=F(t.clip(gt[0,0],gt[-1,0]))
    out=[]
    for tag,q in [('base',w.b),('control',overlay(w,z,'base','carry_control')[0]),('klt',np.load('checks/'+n+'.npz')['b'])]:
        Q=R.from_quat(q[:,4:])
        for span in (1,8,80,160,480):
            b=np.arange(span,len(t))
            b=b[(t[b-span]>=gt[0,0])&(t[b]<=gt[-1,0])]
            a=b-span
            e=np.rad2deg(angle(G[a]*Q[a].inv()*Q[b]*G[b].inv(),u))
            if len(e):
                out.append(dict(route=n,model=tag,seconds=round(np.median(t[b]-t[a]),3),steps=span,count=len(e),rmse=np.mean(e**2)**.5,mean=np.mean(e)))
    return out

def summary():
    scores=read('scores.csv');old={x['route']:x for x in read('locked_summary.csv')}
    assert len(scores)==231
    out=[]
    for n in ALL:
        a=[r for r in scores if r['route']==n and float(r['start'])==0]
        v={tag:np.array([float(r['ape'])for r in a if r['model']==tag]) for tag in ['base','control','klt']}
        assert all(len(x)==8 for x in v.values())
        m={tag:x.mean() for tag,x in v.items()}
        assert abs(float(old[n]['base'])-m['base'])<1.e-7
        resets=[float(r['pct']) for r in scores if r['route']==n and r['model']=='klt' and float(r['start'])>0]
        z=dict(np.load('signals/'+n+'.npz'));valid=np.isfinite(z['base'])
        influence=np.load('checks/'+n+'.npz')['logs'][:,1]
        r=dict(route=n,**m,sift=float(old[n]['final']),change=100*(m['klt']/m['base']-1),vs_control=100*(m['klt']/m['control']-1),wins=sum(v['klt']<v['base']),reset25=resets[0],reset50=resets[1],reset75=resets[2],observed=valid.sum(),steps=len(valid),mean_weight=influence.mean(),supported_deg=np.rad2deg(z['diff'][valid].sum()),missing_deg=np.rad2deg(z['diff'][~valid].sum()))
        out.append(r)
        print(n,*[round(float(x),4)for x in list(r.values())[1:11]],round(influence.mean(),4))
    save('summary.csv',out)
    print('reset mean pct',np.mean([float(r['pct']) for r in scores if r['model']=='klt' and float(r['start'])>0]))
if __name__=='__main__':
    summary()
    save('yaw.csv',sum(map(headings,FOUR),[]))
