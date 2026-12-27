"""Restore the frozen qualified M3ED visual backbone with the shared joint backend."""
import argparse,ast,hashlib,json,shutil
from pathlib import Path
from tools.native_joint.prepare import patch

ENTRY='a3786dd29f0a1a696cf86edb6c208d69d1f746cb5bc00d3b6787220ca01a718b'
CONTROLLED='8e9a92124d37ca195ab31445e6ed06bae9ef9ea16bd2726a6093b4c710f79dbc'
ONLINE_DEPTH='5a1ae88ddaf598e0dd897b4eae1d8e6c746c6c6daa807ee6c6d812170ad107c4'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_late(backend,frozen,out):
    backend=Path(backend).resolve();frozen=Path(frozen).resolve();out=Path(out).absolute();source=frozen/'late-source'
    if out.exists() or out.is_symlink() or any(parent==out or parent in out.parents for parent in [backend,frozen]):
        raise ValueError('New runtime outside source required')
    manifest=json.loads((source/'manifest.json').read_text())['SHA256']
    required=['late-entry.py','leapvo-controlled.py','depth_policies.py','temporal_depth_birth_only.py','vram_runtime.py','baseline-visual.tum']
    for name in required:
        if digest(source/name)!=manifest[name]:raise ValueError('Frozen source hash mismatch: '+name)
    if digest(source/'late-entry.py')!=ENTRY or digest(source/'leapvo-controlled.py')!=CONTROLLED:
        raise ValueError('Frozen source is not the qualified original live_late')
    if digest(frozen/'online_depth.py')!=ONLINE_DEPTH:raise ValueError('Frozen source hash mismatch: online_depth.py')
    for name in ['gyro_bias_ba.py','gyro_bias_graph.py','joint_imu.py','imu_rotation.py']:
        if not (backend/name).is_file():raise ValueError('Missing shared joint backend: '+name)
    code=patch((source/'late-entry.py').read_text());ast.parse(code)
    wrapper=(frozen/'late_entry.py').read_text();ast.parse(wrapper)
    out.mkdir(parents=True)
    shutil.copytree(backend,out/'code/methods/leapvo',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache'))
    for name in required+['manifest.json','upstream-provenance.json']:shutil.copy2(source/name,out/name)
    (out/'late-entry.py').write_text(code);(out/'late_entry.py').write_text(wrapper)
    shutil.copy2(Path(__file__).with_name('timing.py'),out/'native_joint_time.py')
    shutil.copy2(frozen/'calibrate_startup.py',out/'calibrate_startup.py')
    shutil.copy2(frozen/'online_depth.py',out/'online_depth.py')
    receipt=dict(scope='Restore frozen qualified live_late visual/depth/controlled upstream; same shared joint backend and corrected retained camera clock',frozen_visual_source_verified=True,entry_before_sha256=ENTRY,controlled_visual_sha256=CONTROLLED,runtime_sha256={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*.py'))})
    (out/'joint-preparation.json').write_text(json.dumps(receipt,indent=2));return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--backend',required=True);p.add_argument('--frozen',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(prepare_late(a.backend,a.frozen,a.out),indent=2))


if __name__=='__main__':main()
