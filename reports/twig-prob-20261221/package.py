from pathlib import Path
import ast,zipfile
main='instrument trace_turn replay_transfer analyze_transfer isolate strata factorial stress_eval diagnostic gravity_eval gaps gap_summary continuous smooth_first smooth_eval validate_gap verify report preview package'
files=set()
def include(p):
    if p in files or not p.exists():return
    files.add(p)
    for node in ast.walk(ast.parse(p.read_text())):
        if isinstance(node,ast.ImportFrom) and node.module:include(Path(node.module+'.py'))
        if isinstance(node,ast.Import):
            for x in node.names:include(Path(x.name+'.py'))
for name in main.split():include(Path(name+'.py'))
for pat in ['native/*.py','README.md','verify.log','TWIG-transfer.pdf','preview.png','isolate/city.npz','cache/city.npz']:
    files.update(Path('.').glob(pat))
for k in 'calibration old_rates additional second_runs all_steps paths transfer isolated stages strata factor stress_new coverage oracle yaw counter tilt gaps gap_scores missing continuous smooth validation means effect'.split():
    f=Path(k+'.csv')
    assert f.exists(),f
    files.add(f)
for p in ['TWIG-transfer-code','TWIG-transfer']:
    if p=='TWIG-transfer':
        for d in ['data','fits','stats','features','inputs','result','cache','paths','paths_gt','oracle','gaps','paths_gap','tilt','gravity','smooth','paths_smooth','paths_iso']:
            files.update(f for f in Path(d).glob('*.np*') if not f.name.endswith('-lidar.npz'))
    with zipfile.ZipFile(p+'.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3)as z:
        for f in sorted(files):z.write(f)
    with zipfile.ZipFile(p+'.zip')as z:assert z.testzip() is None
    print(p,len(files),'OK')
