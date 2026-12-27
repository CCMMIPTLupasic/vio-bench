"""Prepare a separate existing Schur+AHRS runtime with correct keyframe times."""
import argparse,ast,hashlib,json,shutil
from pathlib import Path


def once(source,old,new):
    if source.count(old)!=1:raise ValueError('Unsupported native joint source contract: '+old[:100])
    return source.replace(old,new)


def patch(source):
    source=once(source,'    pops, kernel_w = ba_mod.pops, ba_mod.compute_kernel_weight',
        '    pops, kernel_w = ba_mod.pops, ba_mod.compute_kernel_weight\n    from native_joint_time import retained_camera_times')
    source=once(source,"slam.gyro_bias_ba.active(float(slam.tlist[n+fixedp-1]))", "slam.gyro_bias_ba.active(float(retained_camera_times(slam,n+fixedp)[-1]))")
    source=once(source,'torch_joint_step(slam.gyro_bias_ba,poses,slam.tlist,fixedp,S,y,ep)',
        'torch_joint_step(slam.gyro_bias_ba,poses,retained_camera_times(slam,n+fixedp),fixedp,S,y,ep)')
    ast.parse(source);return source


def prepare(source,out):
    source=Path(source).resolve();out=Path(out).absolute()
    if out.exists() or out.is_symlink() or source==out or source in out.parents:raise ValueError('New runtime outside source required')
    for name in ['gyro_bias_ba.py','gyro_bias_graph.py','joint_imu.py','imu_rotation.py']:
        if not (source/name).is_file():raise ValueError('Missing joint backend '+name)
    code=patch((source/'leap_stereo.py').read_text())
    shutil.copytree(source,out,ignore=shutil.ignore_patterns('__pycache__','.git','.pytest_cache'))
    (out/'leap_stereo.py').write_text(code);shutil.copy2(Path(__file__).with_name('timing.py'),out/'native_joint_time.py')
    manifest={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ['leap_stereo.py','native_joint_time.py','gyro_bias_ba.py','gyro_bias_graph.py','joint_imu.py']}
    receipt=dict(scope='Existing joint pose/depth/gyro-bias backend; corrected retained-camera time mapping',source_runner_sha256=hashlib.sha256((source/'leap_stereo.py').read_bytes()).hexdigest(),runtime_sha256=manifest)
    (out/'joint-preparation.json').write_text(json.dumps(receipt,indent=2));return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(prepare(a.source,a.out),indent=2))


if __name__=='__main__':main()
