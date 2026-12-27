from pathlib import Path
r=Path.home()/'vb/twig-spatial-20261216/m3ed-sand'
print((r/'stage.log').read_text()[-580:])
