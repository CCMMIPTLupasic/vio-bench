import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

d = Path(__file__).parent.resolve()
with TemporaryDirectory() as tmp:
    with ZipFile(d / "twig-uncertainty-sources.zip") as z:
        z.extractall(tmp)
    here = Path(tmp) / "reports/vio-track-influence-20261215/paired/usage"
    subprocess.run([sys.executable, here / "reproduce.py"], cwd=tmp, check=True)
    for file in [
        "fresh.csv",
        "local.csv",
        "conditional.csv",
        "usage.csv",
        "fresh.json",
        "local.json",
        "direction.json",
        "usage.json",
        "attitude.json",
        "clocks.json",
        "stabilized.json",
        "splice.json",
    ]:
        assert (here / file).read_bytes() == (d / file).read_bytes(), file
        print(file, "identical")
