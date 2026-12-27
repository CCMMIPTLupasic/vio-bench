from pathlib import Path
import shutil,json
base=Path.home()/'vb/twig-calibration-20261216'
assert base.resolve()==base
for i in range(1,35):
    p=base/f'c{i}'
    states=[json.loads(f.read_text()) for f in p.glob('*/state.json')]
    assert (p/'runner.log').read_text().endswith('finished\n')
    assert all(v['status']!='running' for v in states)
    if i not in (1,8,9,10):assert sum(v['status']=='done' for v in states)==len(json.loads((p/'jobs.json').read_text()))
for ds in ('sand','ponds','city'):
    parent=base/('m3ed-'+ds)
    dest=parent/'images'
    assert dest.is_dir() and dest.resolve()==dest
    meta=json.load(open(parent/(ds+'-input.json')))
    assert int((parent/'ready').read_text())==meta['n']
    for side in ('cam0','cam1'):
        assert len(list((dest/'mav0'/side/'data').glob('*.png')))==meta['n']
    assert all(not item.is_symlink() for item in dest.rglob('*'))
    assert all(p.name in ('intrinsics.yaml','gyro.json','depth-manifest.json','mav0') for p in dest.iterdir())
    shutil.rmtree(dest)
    print(ds,'released temporary rectified copies',meta['n'])
