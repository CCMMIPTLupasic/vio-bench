from summary import *
methods=['gauss','continuous','zero','direct','static','gated','smooth','slow','bounded']
def aggregate():
    allrows=read('additional')+read('full')+read('estimated')+read('controls')+read('bounded')
    stress=read('cross')+read('challenge')+read('joint')+read('bounded_joint')
    D={(v['route'],v['model'],float(v['start']),int(v['seed'])):float(v['ape']) for v in allrows}
    J={(v['route'],v['model'],float(v['gain'])):float(v['ape']) for v in stress if v['test']=='joint'}
    stats=[]
    for n in ROUTES:
        for m in methods:
            s=np.array([D[n,m,0,k] for k in range(421,429)])
            assert len(s)==8
            rows=dict(route=n,model=m,ape=s.mean(),low=s.min(),high=s.max(),single=s[0],neg=J.get((n,m,-.01),np.nan),pos=J.get((n,m,.01),np.nan))
            if m!='direct':assert np.isfinite(rows['neg']+rows['pos'])
            stats.append(rows)
    save('compare.csv',stats)
    a=matrix('compare')
    for tag in methods:
        v=col(a,tag,'ape')
        r=np.array([D[n,tag,f,421]/D[n,'continuous',f,421] for n in ROUTES for f in (.25,.5,.75)])
        print(tag,v.round(4),'mean difference %, median %, restart wins/21, mean %, worst % vs continuous',np.round([100*(v/col(a,'continuous','ape')-1).mean(),100*np.median(v/col(a,'continuous','ape')-1),(r<1).sum(),100*(r.mean()-1),100*(r.max()-1)],3))
        print('sand',np.round([float(a['sand',tag][k]) for k in ('neg','single','pos')],3))
if __name__=='__main__':aggregate()
