"""Stage the published M3ED GPU control with repeated depth restricted to points with birth depth."""
import argparse
import hashlib
import json
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

from make_source import drop_missing_birth


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unexpected archived M3ED launcher, missing unique anchor: ' + old)
    return text.replace(old, new)


def write_stage(control, out):
    plan = json.loads((control/'plan.json').read_text())
    if [case['key'] for case in plan['cases']] != ['m3ed'] or plan['vram_variant']['native_lk']:
        raise ValueError('Expected the archived M3ED control before LK filtering')
    entry = (control/'m3ed-entry.py').read_text()
    run = (control/'run.py').read_text()
    # Run the exact entry used for 22.15 m. Keep the archived evaluator, observers,
    # CUDA wrapper and memory sampler, and bypass regeneration of the frozen entry.
    run = replace_once(run, "source=make(Path(p['code_root'])/'methods/leapvo/leap_stereo.py',entry,casefile)",
                       "source=json.loads((H/'birth-control.json').read_text())")
    run = replace_once(run, 'native-lk-e0b9/control/', 'native-lk-e0b9/drop-missing-birth/')
    run = replace_once(run, "result['LK_policy']='all'", """result['LK_policy']='off'
    result['repeated_depth_policy']='drop-missing-birth'
    depth=json.loads((out/'track_depth_summary.json').read_text())
    if depth['accepted_without_birth_depth'] or 'native_lk_ba_row_counts' in depth:
        raise ValueError('Unexpected late depth or LK in the no-LK ablation')
    if full and depth['missing_birth_rows_dropped'] <= 0:
        raise ValueError('No missing-birth candidates encountered in full M3ED')""")
    anchor = "    (out/'result.json').write_text(json.dumps(result,indent=2))"
    run = replace_once(run, anchor, """    if full:
        control = Path(source['control']) / 'm3ed-full'
        for method in ('visual', 'heading'):
            matched = Path('gyro_online') / method / 'matched_position_eval.txt'
            ref = np.loadtxt(control / matched)
            test = np.loadtxt(out / matched)
            if not np.array_equal(ref[:, [0,4,5,6]], test[:, [0,4,5,6]]):
                raise ValueError(f'Different matched GT timestamps or positions for {method}')
        result['same_gt_as_control'] = True
""" + anchor)
    # The archived wrapper sets the CUDA mode as well, before loading LEAP-VO.
    run = replace_once(run, "env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'",
                       "env=dict(os.environ,CUDA_LAUNCH_BLOCKING='0',CUDA_VISIBLE_DEVICES='0'")
    run = replace_once(run, "str(H.parent/'deps')", repr(str(control.parent/'deps')))
    run = replace_once(run, 'from make_visual import make\n', '')
    compile(run, str(out/'run.py'), 'exec')
    files = ('blocking_entry.py', 'leapvo-controlled.py',
             'observer.py', 'pure_visual_observer.py', 'gyro_observer.py', 'online_depth.py',
             'vram_runtime.py', 'heading.py', 'evaluate_live.py', 'replay_emitted.py')
    for name in files:
        if not (control/name).is_file():
            raise FileNotFoundError(control/name)
    base = Path(plan['code_root'])/'methods/leapvo/leap_stereo.py'
    entry, matches = re.subn(r"open\('[^'\n]+/m3ed-observer\.json'\)", "open(Path(__file__).with_name('m3ed-observer.json'))", entry)
    if matches != 1:
        raise ValueError('Expected one archived M3ED observer config')
    for name in files:
        shutil.copyfile(control/name, out/name)
    patched, digest = drop_missing_birth(entry, base, out/'m3ed-entry.py')
    compile(patched, str(out/'m3ed-entry.py'), 'exec')
    (out/'m3ed-entry.py').write_text(patched)
    (out/'run.py').write_text(run)
    plan['vram_variant'].update(name='chunk2-drop-missing-birth', native_lk_policy='off',
                                repeated_depth_policy='drop-missing-birth')
    (out/'plan.json').write_text(json.dumps(plan, indent=2))
    provenance = dict(control=str(control), control_entry_sha256=hashlib.sha256((control/'m3ed-entry.py').read_bytes()).hexdigest(),
                      generated_sha256=hashlib.sha256(patched.encode()).hexdigest(),
                      birth_only_module_sha256=digest, repeated_depth_policy='drop-missing-birth')
    (out/'birth-control.json').write_text(json.dumps(provenance, indent=2))


def prepare(control, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'stage'
        stage.mkdir()
        write_stage(control, stage)
        out.mkdir(exist_ok=False)
        stage.replace(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, default=Path.home()/'vb/native-lk-e0b9-20261129/control')
    parser.add_argument('--out', type=Path, help='New experiment directory (default: sibling of control)')
    args = parser.parse_args()
    control = args.control.resolve()
    out = args.out.resolve() if args.out else control.with_name('drop-missing-birth')
    prepare(control, out)
    print(shlex.join([sys.executable, str(out/'run.py'), 'm3ed', '--full']))
