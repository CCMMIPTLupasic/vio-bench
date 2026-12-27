from trial import *
def results(n,a):
 for span in (.25,.35,.45,.6,1.):
    f=list(fits(a,span))
    for cutoff in (2.,2.5,3.,3.5,4.):
        g=schedule(a,f,idx=cutoff)
        active=[(t-a['native'][0,0],x) for t,x in g.items() if x]
        yield dict(ds=n,span=span,cutoff=cutoff,active=len(active),start=active[0][0] if active else None,last=active[-1][1] if active else None)
if __name__=='__main__':
 rows=[]
 for n in routes:
    a=case(n)
    data=list(results(n,a));rows+=data
    print(n,np.array([q['active'] for q in data]).reshape(5,5),flush=True)
 with open('sensitive.csv','w') as stream:
    w=csv.DictWriter(stream,rows[0]);w.writeheader();w.writerows(rows)
