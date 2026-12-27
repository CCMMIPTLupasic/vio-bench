"""Audit the archived CPU results and regenerate tables and figures."""
import os
import subprocess
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
os.chdir(here)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
subprocess.run([sys.executable,'-m','pytest','-q','test_pose_pass.py','test_shared.py','test_placebo.py'],check=True)
from analyze import evaluate
from effects import run
evaluate(here/'final.zip')
run(complete=True)
import mix
mix.run()
import path_check,endpoint
path_check.run()
endpoint.run()
subprocess.run([sys.executable,'paper.py'],check=True)
