import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

d = Path(__file__).parent.resolve()
with TemporaryDirectory() as tmp:
    with ZipFile(d / "twig-threshold-sources.zip") as z:
        z.extractall(tmp)
    here = Path(tmp) / "reports/vio-track-influence-20261215/paired/conditional/threshold"
    subprocess.run([sys.executable, here / "reproduce.py"], cwd=tmp, check=True)
    for k in ['results.csv','transfer.csv','signals.csv','stress_result.csv','contrasts.csv','stress_grid.csv']:
        assert (here/k).read_bytes()==(d/k).read_bytes(),k
        print(k,'identical')
