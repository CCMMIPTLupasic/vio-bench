import numpy as np
def vertical(x,y,d,dy,*,affine=False):
 # First order rectification displacement from right-camera rotation + baseline direction.
 A=np.column_stack((-(1+y*y),x*y,x,d,d*y))
 if affine:A=np.column_stack((A,np.ones(len(d)),y))
 target=-dy
 w=np.ones(len(d))
 for _ in range(7):
  b=np.linalg.lstsq(A.T@(w[:,None]*A),A.T@(w*target),rcond=1e-8)[0]
  r=A@b-target
  w=1/(1+(r/.25)**2)
 return b
def shift(x,y,d,b):
 return -b[0]*x*y+b[1]*(1+x*x)-b[2]*y+b[4]*d*x
if __name__=='__main__':
 import sys
 from check_depth import read
 for tag in sys.argv[1:]:
  meta,a,fb=read(*tag.split(':'))
  u,v,d,g,n,s,lx,ly,ok,k,dt=a.astype(float)
  x=(u-lx-319.5)/528.727;y=(v-199.5)/528.727
  for c,m in [('lk',(ok>0)&(abs(ly)<2)),('stable',(ok>0)&(abs(ly)<2)&(n>=5)&(s<1.1)),('central',(ok>0)&(abs(ly)<2)&(abs(x)<.35))]:
   b=vertical(x[m],y[m],lx[m],ly[m])
   print(tag,c,m.sum(),np.round(b,3),np.round(np.median(shift(x[m],y[m],lx[m],b)),3),np.round(np.median((g-lx)[m]),3))
