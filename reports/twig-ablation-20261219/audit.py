from experiment import *
from scipy.spatial import cKDTree
def save(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def independent(a,p):
    from scipy.spatial.transform import Rotation as R
    gt=a['gt']
    t=p[:,0]
    best={}
    for i,x in enumerate(gt[:,0]):
        j=int(np.searchsorted(t,x))
        j=min((max(j-1,0),min(j,len(t)-1)),key=lambda k:abs(t[k]-x))
        dist=abs(t[j]-x)
        if dist<.08 and (j not in best or dist<best[j][0]):best[j]=dist,i
    ix=sorted(best)
    x=p[ix,1:4]+R.from_quat(p[ix,4:8]).apply(a['lever'])
    y=gt[[best[j][1] for j in ix],1:4]
    x=x-x.mean(0);y=y-y.mean(0)
    rot,_=R.align_vectors(y,x)
    return len(ix),np.sqrt(np.mean(np.sum((rot.apply(x)-y)**2,axis=1)))
def main():
    allrows=[];results={};extras=list(csv.DictReader(open('sensitivity.csv')))+list(csv.DictReader(open('isolate.csv')))
    for n in routes:
        a=read(n)
        regs=list(csv.DictReader(open(out/(n+'.csv'))))
        assert [x['tag'] for x in regs]==(cases if n in routes[:6] else cases[:-2])
        rows=regs+[x for x in extras if x['route']==n]
        for x in rows:
            tag=x['tag'];p=np.load(out/(n+'-'+tag+'.npy'))
            np.testing.assert_array_equal(p[:,0],a['live'][:,0])
            m,v=independent(a,p)
            assert m==int(x['paired']) and abs(v-float(x['ape']))<1e-8
            results[n,tag]=x
        allrows.extend(regs)
    save('results.csv',allrows)
    summary=[]
    for tag,ref in [(t,'B0') for t in cases[1:]]+[('C2','C1'),('T2','T1')]+[(s,'C2') for s in ['S1','C3','S2','S3','Frot','Flen']]:
        names=[n for n in routes if (n,tag) in results]
        def pct(k):return np.array([(float(results[n,tag][k])/float(results[n,ref][k])-1)*100 for n in names])
        d=pct('ape')
        r=dict(tag=tag,ref=ref,n=len(d),worse=int(sum(d>1e-8)),tie=int(sum(abs(d)<=1e-8)),median=np.median(d),without_largest=np.median(np.delete(d,np.argmax(d))),median_across10=np.median(pct('across10')),median_along10=np.median(pct('along10')))
        summary.append(r)
        print(tag,ref,r['worse'],round(r['median'],3),round(r['without_largest'],3),round(r['median_across10'],3))
    save('summary.csv',summary)
    print(len(results),'independent APE checks passed')
if __name__=='__main__':main()
