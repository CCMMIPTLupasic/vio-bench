from pathlib import Path
import shutil,difflib
root=Path(__file__).parent
live=(root/'../../../../../../../vio-bench-m3ed-direction/tools/native_joint').resolve()
dest=root/'tools/native_joint'
dest.mkdir(exist_ok=True,parents=True)
(root/'tools/__init__.py').write_text('')
patch=[]
for file in ['__init__.py','prepare_online.py','motion_bias.py','packet_scale.py','joint_packet.py','horizon_scale.py','anchor_stream.py','gyro_tilt.py','streaming.py','run_online.py','test_gyro_tilt.py','ONLINE.md']:
    shutil.copyfile(live/file,dest/file)
    old=root/'before'/file
    if old.exists() or file in ('gyro_tilt.py','test_gyro_tilt.py'):
        a=old.read_text().splitlines(True) if old.exists() else []
        b=(live/file).read_text().splitlines(True)
        prefix='tools/native_joint/'+file
        patch.extend(difflib.unified_diff(a,b,fromfile='a/'+prefix if old.exists() else '/dev/null',tofile='b/'+prefix))
(root/'balanced-tilt.patch').write_text(''.join(patch))
