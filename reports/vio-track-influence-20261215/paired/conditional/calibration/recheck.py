"""Recompute all metrics and figures from retained numerical data. No network or GPU."""
from pathlib import Path
import csv,os,sys,hashlib,subprocess
os.chdir(Path(__file__).resolve().parent)
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'

def run(*args):
    print(*args,flush=True)
    subprocess.run([sys.executable,*args],check=True)
if Path("FILES.sha256").exists():
    for line in Path('FILES.sha256').read_text().splitlines():
        h,q=line.split('  ',1)
        if q.endswith(('.zip','.py','.npz')) or q=='motion_runs.csv':
            assert hashlib.sha256(Path(q).read_bytes()).hexdigest()==h,q
run('consolidated.py','final.zip')
rows=list(csv.DictReader(open('validated.csv')))
assert len(rows)==239
assert len({r['task'] for r in rows})==239
run('check_depth.py','depthTree.zip:lidarA','depthSand.zip:lidarB','depthPonds.zip:lidarC','depthCity.zip:lidarD')
run('depth_compare.py','final.zip','m3ed','sand','ponds','city')
run('compare_offsets.py','final.zip')
run('rgbd_eval.py')
run('rgb_validate.py','final.zip')
run('drift_eval.py','final.zip')
run('field_check.py','final.zip')
run('tilt.py')
run('report.py','final.zip','twig-calibration.pdf')
run('contribution.py')
run('preview.py','twig-calibration.pdf')
import fitz
with fitz.open('twig-calibration.pdf') as doc:
    assert len(doc)==19 and len(doc[-1].get_links())>=6
    target=doc[11].get_pixmap(matrix=fitz.Matrix(1,1))
    doc.select([11])
    doc.save("tree-comparison.pdf")
print('OK')
