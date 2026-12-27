from stress import adjust
from full import *
def inspect(n):
    x=dict(np.load('inputs/'+n+'-ref.npz'));inc=np.load('result/'+n+'-angles.npz')['base']
    for gain in [0.,-.01,.01,-.005,.005]:
        ref,v=adjust(x,inc,gain)
        m=Shared('local',value());_,angle=poses(ref,v,m)
        t,w,s,d,noise,h,response,g=np.array(m.diag).T
        use=g>.3
        if not use.any():continue
        print(n,gain,use.sum(),np.round(np.percentile(100*d[use]/w[use],[10,50,90]),3),np.round(np.percentile(100*h[use],[10,50,90]),3),np.round(np.percentile(100*np.sqrt(noise[use])/abs(w[use]),[10,50,90]),3),round(np.rad2deg(angle[-1]),3))
if __name__=='__main__':
    for n in ('sand','ponds','city','m3ed'):inspect(n)
