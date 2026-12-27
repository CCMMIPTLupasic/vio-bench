from gravity import *
from correction import HorizonScale
def test(n):
 a=data(n);z=np.load(n+'.npz');raw=z['raw']
 rv=rotation(a,raw,prep(a,raw),start=15,exact=False)
 y=apply(raw,rv);x=a['native'];state=HorizonScale()
 rates=np.ones(len(x))
 for i in range(0,len(x),2):rates[i]=state.update(x[i,0],x[i,1:4],y[i,1:4])
 p=propagate(a,raw,y,rates)
 g=emit(a,y)
 r=tilt(a,raw,3)
 h=HorizonScale()
 for i in range(0,len(x),2):rates[i]=h.update(x[i,0],x[i,1:4],r[i,1:4])
 b=propagate(a,raw,r,rates)
 np.savez_compressed(n+'-sim.npz',candidate=p,gravity=g,horizon=b,base=z['p'])
 return [n,*[metric(a,v) for v in [z['p'],g,b,p]]]
if __name__=='__main__':
 with open('paired_cpu.csv','w') as stream:
    writer=csv.writer(stream)
    writer.writerow(['ds','base','reference','horizon','combined'])
    for n in DS:
        r=test(n);writer.writerow(r); print(*r)
