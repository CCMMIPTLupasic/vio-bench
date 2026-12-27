"""Complete fixed-lag objective accounting for GraphVIO-owned iSAM2 graphs.

ISAM-generated LinearContainerFactors omit nonlinear error without a point.
Their Gaussian factor is expressed in the owning iSAM2 theta coordinates.
This reference helper evaluates it at local(theta, values). It does not change
factors, optimizer states, noise, or acceptance tolerances and is not wired
into the production backend yet. Arbitrary externally anchored containers are
outside this helper's contract.
"""
import math

def _subset(values,keys):
 import gtsam
 out=gtsam.Values()
 for key in keys:
  if chr(gtsam.Symbol(key).chr())=='x':out.insert(key,values.atPose3(key))
  else:out.insert(key,values.atVector(key))
 return out

def complete_cost(graph,values,theta):
 active=[];priors=[];count=0
 for i in range(graph.size()):
  factor=graph.at(i)
  if factor is None:continue
  if type(factor).__name__=='LinearContainerFactor':
   keys=list(factor.keys());point=_subset(theta,keys);current=_subset(values,keys);priors.append(float(factor.factor().error(point.localCoordinates(current))));count+=1
  else:active.append(float(factor.error(values)))
 a=math.fsum(active);p=math.fsum(priors);return dict(active=a,marginal_prior=p,total=a+p,marginal_factors=count)

def compare_transition(graph,before,after,theta,relative_tolerance=1e-5):
 if not math.isfinite(relative_tolerance) or relative_tolerance<0:raise ValueError('Finite nonnegative tolerance required')
 first=complete_cost(graph,before,theta);last=complete_cost(graph,after,theta)
 delta=math.fsum([last['active']-first['active'],last['marginal_prior']-first['marginal_prior']])
 # Preserve the old active-cost tolerance scale. Large irrelevant Gaussian
 # constants must not silently relax acceptance when the prior is included.
 band=relative_tolerance*max(1.,abs(first['active']));finite=all(math.isfinite(x[k]) for x in [first,last] for k in ['active','marginal_prior','total'])
 return dict(before=first,after=last,complete_delta=delta,tolerance=band,accepted=bool(finite and delta<=band))
