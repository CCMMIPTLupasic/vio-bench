from pathlib import Path
src=Path('right.py').read_text().split('with tempfile.TemporaryDirectory')[0]
src=src.replace("dest.write_bytes(payload.tobytes())","partial=dest.with_suffix('.partial')\n   partial.write_bytes(payload.tobytes())\n   partial.replace(dest)")
Path('prefetch.py').write_text(src+"""
home=Path((run/'ramdir').read_text())
assert home.parent==Path('/dev/shm') and home.name.startswith('vb-fomo-right-')
for ds in ('winter','summer'):
  rows=json.loads((root/'fomo-pilot-20261209-r3/prepared'/ds/'depth-manifest.json').read_text())['frames']
  d=home/ds/'data'
  d.mkdir(parents=True,exist_ok=True)
  def one(f):
    if (run/'release').exists() or (run/(ds+'.ready')).exists():return 0
    return get(f,d)
  with ThreadPoolExecutor(max_workers=4) as pool:
    for j,n in enumerate(pool.map(one,rows[::-1]),1):
      if j%100==0:print(ds,j,round(time.time()),flush=True)
print('complete',flush=True)
""")
s=Path('stage.py').read_text().replace('r.mkdir()',"""assert not (r/'prefetch.py').exists() and (r/'ramdir').exists()""").replace('right.py','prefetch.py').replace('right.log','prefetch.log')
Path('accelerate.py').write_text(s)
