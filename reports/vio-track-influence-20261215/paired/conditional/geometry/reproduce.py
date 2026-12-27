from pathlib import Path
import os,subprocess,sys
d=Path(__file__).absolute().parent
os.chdir(d)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
for args in (['-m','pytest','-q','-W','error','test_info.py'],['audit.py','runs.zip'],['segments.py','runs.zip'],['neighbors.py'],['note.py']):
    subprocess.run([sys.executable,*args],check=True)
