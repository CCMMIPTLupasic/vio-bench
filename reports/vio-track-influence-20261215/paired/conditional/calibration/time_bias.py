from check_depth import read
import numpy as np,sys
for z in sys.argv[1:]:
 meta,a,fb=read(*z.split(':'))
 x,y,d,g,support,spread,lx,ly,ok,k,dt=a
 stable=(support>=5)&(spread<1.10)
 small=stable&(abs(x-320)<100)&(g>3)&(g<7)
 print(z)
 for w in [stable,small]:
  print([round(float(np.median((g-d)[w&(k>=i)&(k<i+84)])),2) for i in range(0,int(k.max()),84)])
