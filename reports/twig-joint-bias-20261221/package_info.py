from pathlib import Path
import ast,zipfile
main='signals correlations info_diag info_predict colored_predict vision_test vision_noise density center test_center verify run_info run_colored run_visual run_center run_weight oracle sand_probe compare_gate final_scores new_report preview_info package_info'
files=set()
def include(p):
    if p in files or not p.exists():return
    files.add(p)
    for node in ast.walk(ast.parse(p.read_text())):
        if isinstance(node,ast.ImportFrom) and node.module:include(Path(node.module+'.py'))
        if isinstance(node,ast.Import):
            for x in node.names:include(Path(x.name+'.py'))
for name in main.split():include(Path(name+'.py'))
for pat in ['*.csv','README.md','*.pdf','preview.png','sand_trace.npz','native/*.py','data/*.npz','fits/*.npz','stats/*.npy','features/*.npz','inputs/*.npz','result/*-epi.npz','result/*-angles.npz','result/*-measurement.npz','result/*-sigma.npy','verify_new.log']:
    files.update(x for x in Path('.').glob(pat) if not x.name.endswith('-lidar.npz'))
with zipfile.ZipFile('TWIG-error-models.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for f in sorted(files):z.write(f)
with zipfile.ZipFile('TWIG-error-models.zip')as z:assert z.testzip() is None
print(len(files),'files verified')
