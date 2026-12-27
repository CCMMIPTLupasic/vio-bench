from pathlib import Path
src=Path('viewer.tpl').read_text()
s=src.replace('__BUNDLE__',Path('payload.json').read_text())
Path('TWIG-explore.html').write_text(s)
