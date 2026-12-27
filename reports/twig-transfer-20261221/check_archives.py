import tempfile,sys,subprocess,zipfile
for fn in ['TWIG-transfer-code','TWIG-transfer']:
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        with zipfile.ZipFile(fn+'.zip')as z:z.extractall(tmp)
        for args in [['report.py']]+([['-c','import diagnostic, gravity_eval, smooth_eval, validate_gap, stress_eval, factorial, continuous, gaps, strata'],['verify.py'],['isolate.py']]if fn=='TWIG-transfer'else []):
            subprocess.run([sys.executable,*args],cwd=tmp,check=True)
