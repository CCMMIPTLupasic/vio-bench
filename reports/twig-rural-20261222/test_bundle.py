import os,sys,zipfile,tempfile,hashlib,subprocess
from pathlib import Path
with tempfile.TemporaryDirectory() as t:
    p=Path(t)
    with zipfile.ZipFile('TWIG-rural.zip')as z:z.extractall(p)
    for line in (p/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1);assert hashlib.sha256((p/f).read_bytes()).hexdigest()==h,f
    env=dict(os.environ,RAW=str(p/'data'),ROOT=t,PYTHONPATH='',MPLCONFIGDIR=str(p/'.mpl'))
    for args in [['-m','pytest','-q','tools/native_joint/test_disparity_bias.py'],['validate_ct.py'],['verify_bias.py'],['injected_ct.py'],['summarize_ct.py'],['report_rural.py']]:
        subprocess.run([sys.executable,*args],cwd=t,env=env,check=True)
    print('pack OK')
