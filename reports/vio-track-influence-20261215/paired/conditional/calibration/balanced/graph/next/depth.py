from diag import *
from tools.native_joint.joint_packet import PacketNoise,_support
from tools.native_joint.packet_scale import bridge,measure
def scales(n,a):
 z=np.load('../../'+n+'.npz');h=z['profile'];q=z['course'];gyro=Rotation.from_quat(z['gyro']);t0=q[0,0]
 for end,br,gain,count,ang,bias,delta in h:
    if count<10:continue
    j=int(end);s=slice(j-2,j+1);x=q[s];r=a['obs'][j-2].astype(float)
    if br:x=bridge(x,gyro[s])
    _,ratio,px,epi=measure(x,r,a['K'],a['T'])
    used,c=_support(ratio,px,epi,PacketNoise(cross_track_px=1.2,preferred_tracks=32))
    assert c==count
    f=r[:,0]<r[:,1];rho=r[:,6];d=norm(r[:,2:4]-a['K'][:2,2])
    def med(m):return np.median(ratio[m]/gain) if sum(m)>3 else np.nan
    ok=(px>5)&(epi<1.2)&(ratio>.3)&(ratio<3.)
    yield [x[-1,0]-t0,gain,delta,np.median(rho[used]),np.median(px[used]),med(used),med(used&f),med(used&~f),med(ok&(rho>.5)),med(ok&(rho<.25)),med(ok&(d>200)),med(ok&(d<180)),med(ok&(px<=12)),med(ok&(px>=18))]
if __name__=='__main__':
 for n in ('winter','summer','m3ed'):
    a=case(n)
    v=np.array(list(scales(n,a)))
    print(n,'gain delta rho px median fwd bwd near far rim mid small large')
    for s in range(0,120,10):
        b=v[(v[:,0]>=s)&(v[:,0]<s+10),1:]
        if len(b):
            print(s,*np.nanmedian(b,axis=0).round(3))
