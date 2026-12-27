from pathlib import Path
r=Path.home()/'vb/twig-ablation-20261215/c2'
assert (r/'park-diagnostic/state.json').exists()
assert not (r/'winter-diagnostic').exists()
(r/'stop').touch()
