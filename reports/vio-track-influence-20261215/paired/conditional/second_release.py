from pathlib import Path
r=Path.home()/'vb/twig-ablation-20261215'
s=r/'power-right2'
assert all(d.read_text().endswith('finished\n') for d in r.glob('e[0-9]*/runner.log'))
assert (s/'summer.ready').exists()
(s/'release').touch()
print('release requested', (s/'right.log').read_text()[-170:])
