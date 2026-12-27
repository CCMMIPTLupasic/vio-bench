"""Common-mask comparisons, independent KLT and an image-only fallback."""
from common import *
def run(key):
    a=read(key);data=np.load('inputs/'+key+'-independent.npz');lk=data['xy']
    oks=dict(fb=np.isfinite(lk[:,0]),ncc80=data['quality']>.8,ncc90=data['quality']>.9,ncc95=data['quality']>.95)
    pairs=predictions(a);rows=[]
    for group,mask,options in [
       ('full',a['rho']>0,{**pairs,**{base+'_'+test:np.where(m[:,None],lk,pairs[base]) for test,m in oks.items()for base in ['latest','first']}}),
       ('matched_fb',oks['fb'],{**pairs,'KLT':lk}),
       ('matched_ncc90',oks['ncc90'],{**pairs,'KLT':lk})]:
        keep,ix,i,j,t,rays,gyro,rgb,p,f=setup({**a,'rho':np.where(mask,a['rho'],0.)})
        weight=2/a['meta']['uncertainty_px'][keep]**2
        x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][keep]))
        for name,xy in options.items():
            pos,it,step=solve(i,j,len(t),ix,x,rays(xy[keep]),gyro,a['rho'][keep],f,weight)
            stats=summary(t,p,align(pos,p))
            rows.append(dict(key=key,group=group,method=name,N=int(keep.sum()),changed=np.sum(np.any(xy[keep]!=pairs['latest'][keep],axis=1)),KLT=np.sum(np.all(xy[keep]==lk[keep],axis=1)),frames=len(t),t0=t[0],t1=t[-1],ref=norm(np.diff(p,axis=0)).sum(),iterations=it,maxstep=step,**stats))
            print(key,group,name,len(t),round(stats['ape'],4),round(stats['length'],3),it,flush=True)
    return rows
if __name__=='__main__':save('replace',run('pathA')+run('pathB'))
