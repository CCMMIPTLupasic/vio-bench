from pathlib import Path
import json
r=Path.home()/'vb/twig-gyrogroup-20261216'
assert all(d.read_text().endswith('finished\n') for d in r.glob('n[0-9]*/runner.log'))
assert sum(json.loads(f.read_text())['status']=='done' for f in r.glob('n*/*/state.json'))==14
s=r/'geometry-right'
assert (s/'summer.ready').exists()
(s/'release').touch()
print('released')
