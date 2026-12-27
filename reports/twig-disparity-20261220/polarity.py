from experiment_offset import *
def test(n):
    a=load(n);z=sequence(n);rows=[]
    for tag in ('positive','negative','positive20','negative20'):
        q=filter_trace(z,Settings(mode='soft',response=.20 if tag.endswith('20') else .125))
        q[:,2]=np.maximum(q[:,2],0) if tag.startswith('positive') else np.minimum(q[:,2],0)
        p=replay(a,q);r=score(n,a,tag,p)
        np.savez_compressed(root/'runs'/(n+'-'+tag+'.npz'),p=p,trace=q)
        print(n,tag,round(r['ape'],4),round(r['change'],2),flush=True)
        rows.append(r)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save('polarity.csv',sum(pool.map(test,runs),[]))
