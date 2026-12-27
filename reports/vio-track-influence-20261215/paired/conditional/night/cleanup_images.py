from pathlib import Path
import shutil,json
base=Path.home()/'vb/twig-spatial-20261216'
assert base.resolve()==base
assert all(f.read_text().endswith('finished\n') for f in base.glob('n[0-9]*/runner.log'))
for ds in ('sand','ponds'):
 parent=base/('m3ed-'+ds)
 dest=parent/'images'
 assert dest.is_dir() and dest.resolve()==dest
 meta=json.load(open(parent/(ds+'-input.json')))
 assert int((parent/'ready').read_text())==meta['n']
 assert len(list((dest/'mav0/cam0/data').glob('*.png')))==meta['n']
 assert all(not item.is_symlink() for item in dest.rglob('*'))
 assert all(p.name in ('intrinsics.yaml','gyro.json','depth-manifest.json','mav0') for p in dest.iterdir())
 shutil.rmtree(dest)
 print(ds,'released temporary rectified copies',meta['n'])
