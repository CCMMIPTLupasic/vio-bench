from evaluate import *
from metric import ROOT
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import TemporaryDirectory
import subprocess, os


def build():
    def put(p):
        z.write(p, p.relative_to(ROOT.parent))

    file = HERE / "TWIG-local-scale.zip"
    with ZipFile(file, "w", ZIP_DEFLATED, compresslevel=2) as z:
        for pattern in ["*.py", "*.csv", "*.md", "*.pdf", "*.tum", "inputs/*.npz"]:
            for p in HERE.glob(pattern):
                put(p)
        for f in [
            "full.py",
            "metric.py",
            "full_blocks.csv",
            "../replay.py",
            "../support.py",
            "../../probe.py",
        ]:
            put((HERE.parent / f).resolve())
        for f in [
            "requirements.txt",
            "tools/native_joint/motion_bias.py",
            "tools/native_joint/__init__.py",
        ]:
            put(ROOT / f)
        for name in "local spatial shared experiment common uncertain stats ape_metric graph measure distribution bridge axes".split():
            put(ROOT / (name + ".py"))
        put(EXT / "observer/ape_metric.py")
    with TemporaryDirectory() as tmp, ZipFile(file) as z:
        z.extractall(tmp)
        wd = Path(tmp) / HERE.relative_to(ROOT.parent)
        for script in (
            "evaluate",
            "local_scale",
            "controls",
            "previous",
            "delayed",
            "other",
            "plot",
        ):
            subprocess.run(
                [sys.executable, "-B", script + ".py"],
                cwd=wd,
                check=True,
                stdout=subprocess.DEVNULL,
            )
        for p in list(HERE.glob("*.csv")) + list(HERE.glob("*.tum")):
            assert (wd / p.name).read_bytes() == p.read_bytes(), p.name
        print(len(z.namelist()), file.stat().st_size)


if __name__ == "__main__":
    build()
