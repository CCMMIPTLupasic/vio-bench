from pathlib import Path
import sys,subprocess,os
d=Path(__file__).absolute().parent
os.chdir(d)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
for args in (['-m','pytest','-q','test_strength.py'],['check_signals.py'],['score.py','runs.zip'],['replay.py'],['note.py']):
    subprocess.run([sys.executable,*args],check=True)
