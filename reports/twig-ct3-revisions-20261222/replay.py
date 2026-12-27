"""Recompute all metrics and regenerate the PDF from the included measurements."""
import subprocess,sys
for task in ('stats','model','axes','graph','controls','split'):
    subprocess.run([sys.executable,'-Werror',task+'.py'],check=True)
subprocess.run([sys.executable,'-m','pytest','-q','check.py'],check=True)
subprocess.run([sys.executable,'report.py'],check=True)
