from pathlib import Path
root=Path.home()/'vb/twig-calibration-20261216'
for x in root.glob('*/summary.json'):print(x.read_text()[:600])
