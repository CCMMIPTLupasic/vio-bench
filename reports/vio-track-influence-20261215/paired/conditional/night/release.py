from pathlib import Path
r=Path.home()/'vb/twig-spatial-20261216'
s=r/'geometry-right'
assert all(d.read_text().endswith('finished\n') for d in r.glob('n[0-9]*/runner.log'))
assert (s/'summer.ready').exists()
(s/'release').touch()
print('release requested', (s/'right.log').read_text()[-170:])
