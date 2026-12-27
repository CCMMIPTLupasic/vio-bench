from pathlib import Path
import shutil
d=Path(__file__).absolute().parent
folder=d/'publish'
folder.mkdir(exist_ok=True)
for path in ['SHA256SUMS']+[q.split('  ')[1] for q in (d/'SHA256SUMS').read_text().splitlines()]:
 p=d/path
 assert p.name==path
 shutil.copyfile(p,folder/path)
