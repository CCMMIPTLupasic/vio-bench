from pathlib import Path
import json,statistics
root=Path.home()/'vb/twig-calibration-20261216'
for batch in [11,12,13,20,17,18,19]:
 for s in sorted((root/('c'+str(batch))).glob('*/offset.txt')):
  mode=s.parent.name.split('-')[-1][6:]
  if mode not in ('MetricSix','MetricN1','MetricP1','AddN1','MetricN05','AddP1'):continue
  a=[list(map(float,row.split())) for row in s.read_text().splitlines()]
  print(batch,mode,*[round(statistics.median(r[i] for r in a),2) for i in [1,2,4]],sum(r[2]<4 for r in a),len(a))
