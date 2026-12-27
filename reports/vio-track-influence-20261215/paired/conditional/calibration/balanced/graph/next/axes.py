from turnfit import *
def vector_pairs(a,span=.8):
 t=a['native'][:,0];T=a['T'][:3,:3]
 start=t.searchsorted(a['stamps'][0])
 gyro=integrate(t[start:],a['stamps'],a['rates'])
 r=Rotation.from_quat(a['native'][:,4:])
 i=start
 for j in range(start+1,len(t)):
    if t[j]-t[i]<span:continue
    dt=t[j]-t[i]
    if norm((a['native'][j,1:4]-a['native'][i,1:4])[None])[0]>.15*dt:
        u=(gyro[i-start].inv()*gyro[j-start]).as_rotvec()@T/dt
        v=(r[i].inv()*r[j]).as_rotvec()@T/dt
        yield j, u, v-u
    i=j
if __name__=='__main__':
 for n in routes:
    a=case(n)
    print(n)
    for length in (.4,1.,2.):
        idx,u,b=zip(*vector_pairs(a,length));u,b=np.array(u),np.array(b)
        print(length,'gain%/sd',np.round([np.array(regression(np.stack([x,y],1)))[1:]*100 for x,y in zip(u.T,b.T)],2).ravel(),'rms',np.round(np.std(u,axis=0),3))
