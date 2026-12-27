import sys,zipfile
from pathlib import Path
src=Path.home()/'vb/balanced-20261213/balanced/tools/native_joint'
with zipfile.ZipFile(sys.stdout.buffer,'w',zipfile.ZIP_DEFLATED) as z:
 for file in sorted(src.glob('*.py')):
  z.write(file,file.name)
