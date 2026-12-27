from experiment import *
def extend(s,y):
    # Signed lower bound from direct fit. If stereo is present its sign takes priority.
    return np.where((s*y>=0.)&(abs(y)>abs(s)),np.clip(y,-.2,.2),s)
def options(a,g,edges,z):
    y=estimate(a,g,edges);s=a['s']
    nom=np.ones((len(s),4))
    A=extend(s,y[:,2])
    B=extend(s,y[:,5])
    M=extend(s,y[:,0])
    # Require consistent evidence from disparity and step fit.
    both=np.where(y[:,2]*y[:,5]>0,np.sign(y[:,2])*np.minimum(abs(y[:,2]),abs(y[:,5])),0.)
    C=extend(s,both)
    w=get_weights(edges,z)
    return dict(bound=(A,nom),pixel=(B,nom),unshrunk=(M,nom),agree=(C,nom),weighted=(A,w),
                missing=(np.where(s==0,A,s),nom),
                sign=(np.where(s!=0,A,0.),nom))
def check(n):
    a,g,edges,z=load(n);ref=dict(np.load('data/'+n+'-eval.npz'))
    out=[]
    for name,(s,w) in options(a,g,edges,z).items():
        p=run(a,edges,s,w)
        row=metrics(n,name,ref,p)
        np.savez_compressed('paths/'+n+'-'+name+'.npz',p=p,target=s)
        print(n,name,round(row['ape'],6),round(row['pct'],3),flush=True)
        out.append(row)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(pool.map(check,ROUTES),[])
    save('supplement.csv',out)
