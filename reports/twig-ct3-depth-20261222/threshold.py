from common import *
def run(key):
    a=read(key);masks=np.load('inputs/'+key+'-masks.npy')
    np.testing.assert_array_equal(masks[:,2],np.isfinite(np.load('inputs/'+key+'-independent.npz')['xy'][:,0]))
    rows=[]
    for rule,mask in zip(('forward','0.25','0.50','1.00'),masks.T):
        keep,ix,i,j,t,rays,gyro,rgb,p,f=setup({**a,'rho':np.where(mask,a['rho'],0.)})
        weight=2/a['meta']['uncertainty_px'][keep]**2
        x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][keep]))
        for tracker,y in predictions(a).items():
            q,it,step=solve(i,j,len(t),ix,x,rays(y[keep]),gyro,a['rho'][keep],f,weight)
            stats=summary(t,p,align(q,p))
            rows.append(dict(key=key,tracker=tracker,rule=rule,N=keep.sum(),frames=len(t),iterations=it,maxstep=step,**stats))
            print(key,tracker,rule,len(t),round(stats['ape'],4))
    return rows
if __name__=='__main__':save('threshold',run('pathA')+run('pathB'))
