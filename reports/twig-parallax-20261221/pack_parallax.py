from pathlib import Path
import ast,zipfile
main='reestimate add_checks sham diagnostics compare_diag longterm path_test second third region extra uncertainty perturb depth_reference final check_module parallax_report render pack_parallax'
files=set()
def include(p):
    if p in files or not p.exists():return
    files.add(p)
    for node in ast.walk(ast.parse(p.read_text())):
        if isinstance(node,ast.ImportFrom) and node.module:include(Path(node.module+'.py'))
        if isinstance(node,ast.Import):
            for x in node.names:include(Path(x.name+'.py'))
for name in main.split():include(Path(name+'.py'))
for pat in ['additional.csv','cross.csv','bias_runs.csv','calibration.csv','old_rates.csv','interventions.csv','parallax*.csv','second*.csv','third*.csv','region*.csv','extra*.csv','perturb*.csv','sparse_depth.csv','block.csv','deltas.csv','paths.csv','all_*.csv','horizons.csv','README.md','TWIG-parallax.pdf','preview.png','00*-0.png','native/*.py','data/*.npz','fits/*.npz','stats/*.npy','features/*.npz','inputs/*.npz','extra/*.npz','result/*.npz','result/*.npy','checked.log']:
    files.update(Path('.').glob(pat))
for suffix in ['','-code']:
    archive='TWIG-parallax'+suffix+'.zip'
    chosen=files if not suffix else {f for f in files if f.suffix in ('.md','.py','.png','.pdf','.log','.csv') and f.stat().st_size<1200000}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(chosen):z.write(f)
    with zipfile.ZipFile(archive)as z:assert z.testzip() is None
    print(archive,len(chosen),'files verified')
