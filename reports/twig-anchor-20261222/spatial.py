from controls import *
def main():
    panel=[];fit=[]
    for n in cars:
        a=np.load('sparse/'+n+'.npz')['data'].astype(float);f,d,r,k,s,t,h,w,m,u,v=a.T
        hist=np.load('runs/'+n+'-'+PROPOSED+'.npz')['history']
        K=obs(n)['K'];i=(f//2).astype(int).clip(0,len(hist)-1)
        x=(u-K[0,2])/K[0,0];err=d+1.5-r
        valid=(h>0)&(k>=5)&(s<1.10)
        for tag,l in [('stable',valid),('klt',w>0),('klt_stable',(w>0)&valid)]:
            z=hist[i,12];b=hist[i,10];slope=hist[i,8];sel=hist[:,11]>0
            fit.append(dict(route=n,subset=tag,N=l.sum(),offset=np.median(err[l]),intercept=np.median(hist[sel,10]),slope=np.median(hist[sel,8]),applied=np.median(hist[sel,12]),residual=np.median((err-z)[l]),mae0=np.median(abs(err[l])),mae=np.median(abs((err-z)[l])),mae_affine=np.median(abs((err-b-slope*x)[l]))))
            for axis,variable,bins in [('x',u,np.arange(128,641,64)),('time',f,np.linspace(0,max(f)+1,13))]:
                for j,(lo,hi) in enumerate(zip(bins,bins[1:])):
                    mask=l&(variable>=lo)&(variable<hi)
                    if mask.sum()==0:continue
                    panel.append(dict(route=n,subset=tag,axis=axis,idx=j,N=mask.sum(),x=np.median(variable[mask]),px=np.median(err[mask]),pred=np.median((b+slope*x)[mask]),applied=np.median(z[mask])))
    save('spatial',panel);save('probe',fit)
if __name__=='__main__':main()
