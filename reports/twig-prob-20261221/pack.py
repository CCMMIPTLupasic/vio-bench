from pathlib import Path
import ast,zipfile
main='measure calibrate memory quality identify trials gain test_memory color_test stress_prob outcome check pdf draw pack'
files=set()
def include(p):
    if p in files or not p.exists():return
    files.add(p)
    for node in ast.walk(ast.parse(p.read_text())):
        if isinstance(node,ast.ImportFrom) and node.module:include(Path(node.module+'.py'))
        if isinstance(node,ast.Import):
            for x in node.names:include(Path(x.name+'.py'))
for name in main.split():include(Path(name+'.py'))
for pat in ['native/*.py','README.md','tests.log','TWIG-probability.pdf','preview.png','parameters.json','memory.json','obs/*.npz']:
    files.update(Path('.').glob(pat))
for k in 'calibration old_rates additional calib_test calib_summary residuals identifiability pilot angle_metrics angle_summary series_yaw main ar_trials ar_full paths_prob effect_prob memory_scores stress_prob swap_ar'.split():
    f=Path(k+'.csv')
    assert f.exists(),f
    files.add(f)
for p in ['TWIG-probability-code','TWIG-probability']:
    if p=='TWIG-probability':
        for d in ['data','fits','stats','features','inputs','result','extra']:
            files.update(f for f in Path(d).glob('*.np*') if not f.name.endswith('-lidar.npz') and not f.name.startswith('spot_'))
    with zipfile.ZipFile(p+'.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3)as z:
        for f in sorted(files):z.write(f)
    with zipfile.ZipFile(p+'.zip')as z:assert z.testzip() is None
    print(p,len(files),'OK')
