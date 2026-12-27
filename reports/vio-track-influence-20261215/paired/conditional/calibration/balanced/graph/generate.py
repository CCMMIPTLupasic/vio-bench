from pathlib import Path
src=Path('lib/tools/native_joint/joint_packet.py').read_text()
def change(old,new):
 global src
 assert old in src,old
 src=src.replace(old,new)
change('from .packet_scale','from tools.native_joint.packet_scale')
change('    preferred_tracks: int = 0','    lateral: float = .02\n    preferred_tracks: int = 0')
change('    return r, J, A, np.minimum(i, j)','    return r, J, A, np.minimum(i, j), -D @ _cross(gain*step)')
change('r, J, A, edge = _vision','r, J, A, edge, side = _vision')
change('    H[:, :, 9] = A','    H[:, :, 9] = A\n    H[:, :, 10:] = side')
change(', 10))',', 13))')
change(', 10)/',', 13)/')
change('(-1, 10)','(-1, 13)')
change('[noise.bias**-2]*3 + [0.]','[noise.bias**-2]*3 + [0.] + [noise.lateral**-2]*3')
change('zeros(10)','zeros(13)')
change('step = Rotation.from_rotvec(.5*(d[:-1]+d[1:])).apply(step)*gain','step = Rotation.from_rotvec(.5*(d[:-1]+d[1:])+x[10:]).apply(step)*gain')
Path("graph/direction.py").write_text(src)
