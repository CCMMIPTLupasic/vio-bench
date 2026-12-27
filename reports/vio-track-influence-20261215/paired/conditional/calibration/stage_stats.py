from pathlib import Path
import json
d=Path.home()/'vb/twig-calibration-20261216'
for p in d.glob('m3ed*/*input.json'):
 m=json.loads(p.read_text());print(p.name,m['calibration']['fx']*m['calibration']['baseline_m'],m['n'])
for p in d.glob('c*/runner.log'):print(p.parent.name,len(list(p.parent.glob('*/result.json'))),p.read_text().endswith('finished\n'))
