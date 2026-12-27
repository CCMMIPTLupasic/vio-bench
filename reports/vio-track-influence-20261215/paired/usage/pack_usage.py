import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

d = Path(__file__).resolve().parent
base = "reports/vio-track-influence-20261215/paired/"
target = d / "twig-uncertainty-sources.zip"
prefix = base + "usage/"
with ZipFile(target, "w", ZIP_DEFLATED) as out, ZipFile(d.parent / "twig-track-sources.zip") as archive:
    for key in archive.namelist():
        if key.startswith("tools/"):
            out.writestr("vio-track-influence/" + key, archive.read(key))
        elif key.startswith(
            ("reports/vio-gpu-session-20261211/", "reports/vio-window-study-20261212/")
        ) or key in [
            base + name
            for name in [
                "stress.csv",
                "revisions.zip",
                "m3ed.zip",
                "measurements.zip",
                "README.md",
            ]
        ]:
            out.writestr(key, archive.read(key))
    out.writestr("requirements.txt", archive.read("requirements.txt") + b"torch\n")
    out.write(d / "README.md", "README.md")
    for name in [
        "reproduce",
        "local_probe",
        "forecast",
        "direction",
        "validate_usage",
        "path_parts",
        "attitude", "clocks",
        "stabilized",
        "paper",
        "test_model", "test_more",
        "test_usage",
        "hook",
    ]:
        out.write(d / (name + ".py"), prefix + name + ".py")
    for name in [
        "README.md",
        "twig-uncertainty.pdf",
        "fresh.csv",
        "local.csv",
        "conditional.csv",
        "usage.csv",
        "fresh.json",
        "local.json",
        "direction.json",
        "usage.json",
        "attitude.json", "clocks.json",
        "stabilized.json",
        "splice.json",
        "rotation.npz",
        "measured.zip",
        "u1.zip",
        "u2.zip",
    ]:
        out.write(d / name, prefix + name)
    for p in d.glob("*.svg"):
        out.write(p, prefix + p.name)
with ZipFile(target) as z:
    assert z.testzip() is None
(d / "SHA256SUMS").write_text(
    "".join(
        hashlib.sha256((d / k).read_bytes()).hexdigest() + "  " + k + "\n"
        for k in [target.name, "twig-uncertainty.pdf", "usage.csv", "usage.json"]
    )
)
print(target.stat().st_size)
