import tempfile,sys,subprocess,zipfile
for fn in ['TWIG-probability-code','TWIG-probability']:
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        with zipfile.ZipFile(fn+'.zip')as z:z.extractall(tmp)
        for args in [['pdf.py'],['outcome.py']]+([['-c','import measure,stress_prob,color_test,quality,identify; measure.extract("city")'],['check.py']]if fn=='TWIG-probability'else [['calibrate.py'],['memory.py']]):
            subprocess.run([sys.executable,*args],cwd=tmp,check=True)
