"""Validate published sources and metric receipts without datasets or GPU."""
import ast
import hashlib
import json
from pathlib import Path


def main():
    base=Path(__file__).resolve().parent;root=base.parents[3]
    manifest=json.loads((base/'source-manifest.json').read_text())
    for row in manifest['files']:
        p=root/row['published'];data=p.read_bytes()
        assert hashlib.sha256(data).hexdigest()==row['sha256'],p
        if p.suffix=='.py':ast.parse(data,filename=str(p))
    for row in manifest['frozen_restore']:
        p=base/row['published'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],p
    oracle=json.loads((base/'length-oracle-results.json').read_text())
    assert len(oracle['results'])==15 and oracle['GT_used']==1191
    rows={r['variant']:r for r in oracle['results'] if r['source']=='first_proposal'}
    assert 3.70<rows['baseline']['APE_m']<3.71
    assert 3.25<rows['chord_3s']['APE_m']<3.26
    assert all(r['direction_preserved'] and r['no_extrapolation'] for r in oracle['checks'])
    attempts=json.loads((base/'attempt-results.json').read_text())
    assert attempts['rows'] and all('source' in r for r in attempts['rows'])
    print('Archive verified:',len(manifest['files']),'source files,',len(manifest['frozen_restore']),'frozen snapshots;15 oracle results')


if __name__=='__main__':main()
