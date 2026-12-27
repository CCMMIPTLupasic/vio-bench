"""Exploratory influence functions for the graph-vs-observer heading residual."""
from blend import *
import inspect
source=inspect.getsource(Blend).replace('class Blend:', 'class Robust:')
source=source.replace('threshold,weight,limit,usegyro','threshold,weight,limit,mode').replace('self.usegyro=usegyro','self.usegyro=False;self.mode=mode;self.speed=0.')
source=source.replace('self.offset+=dt*weight*self.diff*gain','''self.speed=beta*self.speed+(1.-beta)*np.linalg.norm(pose[1:4]-p0)/dt
                a=self.speed*abs(self.rate)
                if self.mode in ('load','both'):
                    weight*=a*a/(a*a+.5**2)
                if self.mode in ('cauchy','both'):
                    gain=gain**2
                if self.mode=='biweight':
                    gain=max(0.,1.-(self.diff/max(lim,1.e-12))**2)**2
                if self.mode=='exp':
                    gain=np.exp(-(self.diff/max(lim,1.e-12))**2)
                self.offset+=dt*weight*self.diff*gain''')
exec(source)
exec(inspect.getsource(trial).replace('def trial','def retest').replace('b=Blend(*params)','b=Robust(*params);tilt=GyroTilt(speed_mps=3.)').replace("a['post']","a['pre']").replace('u=b.step(p,raw','v=tilt.advance(p,g[:4],bool(g[4]),w.impulse)\n        u=b.step(v,raw'))
modes={tag:(10.,.5,.005,tag) for tag in ('cauchy','biweight','load','both','exp')}
modes.update(reference=(10.,0.,.005,'none'),half=(10.,.5,.005,'none'),wide=(10.,.5,.01,'both'),large=(10.,.75,.005,'both'))
folder_out=Path('blend_safe');folder_out.mkdir(exist_ok=True)
exec(inspect.getsource(study).replace('p,u=trial','p,u=retest'))
if __name__=='__main__':save('blend-safe.csv',sum(map(study,('sand','park','garden','ponds','city','m3ed','summer','winter','rosario','grass1','grass2','rough')),[]))
