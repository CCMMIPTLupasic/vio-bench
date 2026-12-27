import trials
from supported import Support
class Stress(Support):
    def __init__(self,fb,mode):
        if mode in ('base','old'):self.alone=trials.AnchorScale(fb)
        else:super().__init__(fb,mode)
    def common(self,K):
        if hasattr(self,'alone'):return self.alone.common(K)
        return super().common(K)
    def step(self,*args):
        if hasattr(self,'alone'):return self.alone.step(*args)
        return super().step(*args)
    def __getattr__(self,key):
        if key!='alone' and 'alone' in self.__dict__:return getattr(self.alone,key)
        raise AttributeError(key)
trials.Trial=Stress
if __name__=='__main__':
    trials.batch(trials.cars,['base','old','check_old','check_signed','check_edge'],[0.],[-.5,.5])
