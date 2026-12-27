from pathlib import Path
import tempfile,subprocess,sys,zipfile,hashlib
with tempfile.TemporaryDirectory() as td:
    with zipfile.ZipFile('TWIG-disparity-sources.zip') as ar:ar.extractall(td)
    for row in (Path(td)/'SHA256SUMS').read_text().splitlines():
        h,f=row.split('  ',1)
        assert hashlib.sha256((Path(td)/f).read_bytes()).hexdigest()==h
    work=Path(td)/'twig-disparity-20261220'
    for fn in ('build','votes','breakdown','report','live_test','verify'):
        subprocess.run([sys.executable,'-B',fn+'.py'],cwd=work,check=True)
    assert (work/'stereo-scale.patch').read_bytes()==Path('stereo-scale.patch').read_bytes()
    print('Archive OK')
