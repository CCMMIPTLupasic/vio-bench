from diag import *
from score import score
from tools.native_joint import streaming
from full import replay
import radial_solver as rs,sys
def run(n,mode='main'):
 a=case(n,mode)
 streaming.JointStepper=rs.JointStepper
 for tag,exp,m,l in [('angle',1,1,1),('angle2',2,1,1),('angle4',4,1,1),('sector',0,1,1),('med',2,1,0),('lin',2,0,1)]:
    rs.exponent=exp;rs.use_median=m;rs.linear=l;rs.sector=tag=='sector'
    p,y,d=replay(a,'balanced-tilt');q,_=score(n,a,p,y)
    print(n,tag,*[round(q[k],5) for k in ('ape','end','step10')],flush=True)
    yield dict(ds=n,variant=tag,**q)
if __name__=='__main__':
 n=sys.argv[1]
 out=list(run(n))
 with open(n+'-ray.csv','w') as stream:
    w=csv.DictWriter(stream,out[0]);w.writeheader();w.writerows(out)
