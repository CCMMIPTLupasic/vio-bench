from pathlib import Path
src=Path('lib/tools/native_joint/joint_packet.py').read_text()
def change(old,new):
 global src
 assert old in src,old
 src=src.replace(old,new)
change('from .packet_scale','from tools.native_joint.packet_scale')
change('def _solve(packet, gyro, rows, K, T, gain, start, noise):','def _solve(packet, gyro, rows, K, T, gain, start, noise, up, tau, variant):')
change('    if noise.depth_rel:', '''    horiz = np.eye(3)-np.outer(up,up)
    attenuation = np.exp(-dt/tau)
    for k in range(2):
        section=slice(3*k,3*k+3)
        if variant in ("memory","full","half"):
            mean=attenuation[:k+1].prod()*(horiz@start)
            if variant!="memory":
                u=(innov[0]-start) if k==0 else innov.sum(axis=0)-start
                mean+= (1. if variant=="full" else .5)*(horiz@u)
            rhs[section]+=mean/noise.angle**2
        else:
            alpha=float(variant)*np.expm1(dt[k]/tau)/noise.gyro**2
            prior[section,section] += horiz*(alpha-noise.angle**-2)
    if noise.depth_rel:''')
change('dx = _solve(packet, gyro, rows[keep], K, T, gain, start, noise)','dx = _solve(packet, gyro, rows[keep], K, T, gain, start, noise,self.up,self.tau,self.variant)')
change('np.linalg.norm(dx[:6]) <= .03','np.linalg.norm(dx[:6]) <= .08')
Path("graph/maptilt.py").write_text(src)
