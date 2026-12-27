"""Rebase each head correction on the same updated graph. Never integrate past estimates."""
import numpy as np


class HeadCorrection:
    def __init__(self):
        self.start=None
        self.last=np.zeros(3)
    def step(self,delta,n,first,last,support):
        if self.start is None:
            self.start=first
            return np.zeros((last-first+1,3))
        if last==first:
            return self.last[None].copy()
        if last!=n-1 or last-first!=1 or support<2 or support>=len(delta):
            raise ValueError("Unsupported head or optimization window")
        cutoff=max(self.start,last-support)
        result=delta[first+len(delta)-n:last+1+len(delta)-n]-delta[cutoff+len(delta)-n]
        self.last=result[-1].copy()
        return result
