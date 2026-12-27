"""Average of m²/v under independent random signs conditional on magnitudes."""
import numpy as np
class NullMoments:
    def __init__(self,t):
        self.t=t
        self.sq=np.zeros(2);self.weighted=np.zeros(2);self.mass=0.
    def push(self,dt,e,w):
        beta=np.exp(-dt/self.t)
        self.sq*=beta**2;self.weighted*=beta;self.mass*=beta
        if not np.isfinite(e+w):return np.zeros(2)
        g2=np.square([e,w*e])
        self.mass+=1-beta
        self.sq+=(1-beta)**2*g2
        self.weighted+=(1-beta)*g2
        return np.divide(self.sq,self.mass*self.weighted,out=np.zeros(2),where=self.weighted>0.)
