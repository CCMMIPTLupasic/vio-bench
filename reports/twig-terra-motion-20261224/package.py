from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
src=Path("../../vio-bench-m3ed-direction")
with ZipFile("TWIG-terra-motion.zip","w",ZIP_DEFLATED) as z:
    for pattern in (
        "inputs/*","windows/*/*.npz","control/*.npz",
        "anchors.npy","banks.npy","masked.npy","stream.npz","reference.npz",
        "transfer.csv","dev.csv","test.csv","prior.csv","prior_observer.csv","summary.csv",
        "continuous.csv","stream.csv","external.csv","full_control.csv",
        "trial.py","transfer.py","run.sh","score.py","full_control.py","test_replay.py",
        "mixture.py","fusion.py","rolling.py","long_graph.py","graph_test.py","short_factor.py","ape_metric.py",
        "protocol.md","clips.txt","README.md","requirements.txt"):
        for p in sorted(Path(".").glob(pattern)):
            z.write(p)
    z.writestr("tools/__init__.py","")
    for n in ("__init__","depth_motion","test_depth_motion","revision_model","revisions_torch","uncertainty","uncertainty_torch","motion_bias"):
        p=Path("tools/native_joint")/(n+".py")
        z.write(src/p,str(p))
