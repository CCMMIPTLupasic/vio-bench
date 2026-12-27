import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

d = Path(__file__).parent.resolve()
with TemporaryDirectory() as tmp:
    with ZipFile(d / "twig-conditional-sources.zip") as z:
        z.extractall(tmp)
    here = Path(tmp) / "reports/vio-track-influence-20261215/paired/conditional"
    subprocess.run([sys.executable, here / "reproduce.py"], cwd=tmp, check=True)
    for k in ['endpoint.csv','path.csv','mix.csv','summary.csv','checks.json','effects.csv','metrics.csv','audit.json']:
        assert (here/k).read_bytes()==(d/k).read_bytes(),k
        print(k,'identical')
