from fit_conditional import *
def stats():
    results=[];hist=[]
    for n in routes:
        d=dataset(n)
        for task in tasks:
            Y=d[task];idx=d[task+'_idx'];X=d['raw'][idx]
            for j,f in enumerate(features):
                lo,hi=np.percentile(d['raw'][:,j],[25,75]);a,b=X[:,j]<=lo,X[:,j]>=hi
                if lo>=hi or min(a.sum(),b.sum())<8:continue
                sa,sb=[np.median(np.linalg.norm(Y[o],axis=1)) for o in (a,b)]
                ls=[np.median(np.linalg.norm(Y[o]-np.median(Y[o],axis=0),axis=1)) for o in (a,b)]
                results.append(dict(route=n,task=task,feature=f,low_cut=lo,high_cut=hi,low=sa,high=sb,ratio=sb/max(sa,1.e-10),centered_ratio=ls[1]/max(ls[0],1.e-10)))
            for key in ('flat','all'):
                p=np.load(P/(task+'-pred.npz'))
                s=np.exp(p[f'route_{n}_T_{key}'][idx])
                # Center each axis first for this descriptive shape diagnostic only.
                absr=abs((Y-np.median(Y,0))/s[:,None]);absmad=np.median(absr,0)
                for k,r in enumerate((absr/absmad).T):
                    hist.append(dict(route=n,task=task,axis=k,model=key,tail=np.percentile(r,99),beyond6=np.mean(r>6),beyond10=np.mean(r>10),p95=np.percentile(r,95)))
    save('effects.csv',results);save('shapes.csv',hist)
    for task in tasks:
        print(task)
        for f in ('speed','turn','acc_hf','gyro_hf','distance','spread'):
            r=[x['centered_ratio'] for x in results if x['feature']==f and x['task']==task]
            print(f,round(np.median(r),2),sum(x>1. for x in r),end='  ')
        for key in ('flat','all'):
            rows=[r for r in hist if r['task']==task and r['model']==key]
            print(key,np.round([np.median([r[f] for r in rows]) for f in ('tail','beyond6')],3),end=' ')
        print()
if __name__=='__main__':stats()
