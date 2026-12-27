from pathlib import Path
import ast,zipfile
main='signals vision_noise check_filter eval_bias support localize run_bias run_controls aggregate_bias bias_report preview_bias pack_bias'
files=set()
def include(p):
    if p in files or not p.exists():return
    files.add(p)
    for node in ast.walk(ast.parse(p.read_text())):
        if isinstance(node,ast.ImportFrom) and node.module:include(Path(node.module+'.py'))
        if isinstance(node,ast.Import):
            for x in node.names:include(Path(x.name+'.py'))
for name in main.split():include(Path(name+'.py'))
for pat in ['bias*.csv','local_summary.csv','examples.csv','episodes.csv','interventions.csv','series.csv','control*.csv','additional.csv','cross.csv','calibration.csv','old_rates.csv','README.md','TWIG-visual-bias.pdf','preview.png','native/*.py','data/*.npz','fits/*.npz','stats/*.npy','features/*.npz','inputs/*.npz','result/*-epi.npz','result/*-angles.npz','result/*-measurement.npz','result/*-sigma.npy','checks.log']:
    files.update(x for x in Path('.').glob(pat) if not x.name.endswith('-lidar.npz'))
with zipfile.ZipFile('TWIG-visual-bias.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for f in sorted(files):z.write(f)
with zipfile.ZipFile('TWIG-visual-bias.zip')as z:assert z.testzip() is None
print(len(files),'files verified')
