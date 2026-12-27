import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

d = Path(__file__).parent.resolve()
with TemporaryDirectory() as tmp:
    with ZipFile(d / "twig-geometry-sources.zip") as z:
        z.extractall(tmp)
    here = Path(tmp) / "reports/vio-track-influence-20261215/paired/conditional/geometry"
    subprocess.run([sys.executable, here / "reproduce.py"], cwd=tmp, check=True)
    for k in ['results.csv','segments.csv','events.csv','diagnostics.csv','summary.csv','comparisons.csv','spatial.csv']:
        assert (here/k).read_bytes()==(d/k).read_bytes(),k
        print(k,'identical')
