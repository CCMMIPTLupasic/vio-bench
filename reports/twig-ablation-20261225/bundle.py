"""Build the replay package from the local TWIG reports workspace."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent
src = root.parent / "twig-velocity-20261217" / "observer"
old = root.parent / "twig-ablation-20261219"
graph = root.parent / "twig-scale-sign-20261223"
with ZipFile(
    root / "TWIG-ablation.zip", "w", compression=ZIP_DEFLATED, compresslevel=3
) as z:

    def add(f, name):
        if f.is_file() and "__pycache__" not in f.parts and not f.name.startswith("."):
            z.write(f, Path("TWIG-ablation") / name)

    for name in "ablate.py aggregate.py ape_metric.py audit.py common.py matching.py requirements.txt run.sh protocol.md results.csv summary.csv roles.csv isolate.csv sensitivity.csv metrics.csv paired.csv prefix.csv".split():
        assert (root / name).is_file()
        add(root / name, name)
    for pat in [
        "README.md",
        "*.pdf",
        "baseline/*.npy",
        "runs/*.npy",
        "runs/*.csv",
        "visual/*.csv",
        "visual/*.py",
        "visual/extra/*.npz",
    ]:
        for f in root.glob(pat):
            add(f, f.relative_to(root))
    for base, dest, patterns in [
        (src, "observer", ["tools/**/*.py", "observer.lock.json", "walkthrough.py"]),
        (old, ".", ["data/records/*.npz", "data/frozen/*.npz"]),
        (graph, "visual", ["inputs/*.npz", "windows/*/*.npz"]),
    ]:
        for pat in patterns:
            for f in base.glob(pat):
                add(f, Path(dest) / f.relative_to(base))
