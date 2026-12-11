"""Prepare a new qualified standard-BA runtime with an inert-by-default bank hook."""
import argparse,ast,hashlib,json,shutil
from pathlib import Path


def replace_once(source,old,new):
    if source.count(old)!=1:raise ValueError('Unsupported native geometry source contract: '+old[:100])
    return source.replace(old,new)


def patch_runner(source):
    source=replace_once(source,'    a = ap.parse_args()',
        """    ap.add_argument('--native-geometry-bank',help='Frozen offline geometric precision bank from this exact capture')
    ap.add_argument('--native-geometry-variant',choices=('control','multiview','gyro','combined'),default='control')
    ap.add_argument('--native-geometry-components',choices=('pixel','depth','joint'),default='joint')
    ap.add_argument('--allow-offline-geometry',action='store_true',help='Acknowledge full-route baseline seed context; not online VIO')
    a = ap.parse_args()""")
    source=replace_once(source,'        configure_slam(slam,a)',
        """        configure_slam(slam,a)
        from geometry_runtime import configure as configure_geometry
        configure_geometry(slam,a)""")
    source=replace_once(source,'        input_weights = weights',
        """        input_weights = weights
        geometry_factor=getattr(slam,'native_geometry',None)
        geometry_q=None
        if geometry_factor is not None:
            geometry_q=geometry_factor.weights(slam,ii,jj,kk,targets)
            if geometry_factor.components in ('pixel','joint'):
                weights=weights*geometry_q[None,:,None]""")
    source=replace_once(source,'            r = torch.cat([r, dr], dim=2)',
        """            if geometry_q is not None and geometry_factor.components in ('depth','joint'):
                dw=dw*geometry_q[None,:,None,None]
            r = torch.cat([r, dr], dim=2)""")
    ast.parse(source)
    return source


def prepare(source,out):
    source=Path(source).resolve();out=Path(out).absolute()
    if out.exists() or out.is_symlink() or source==out or source in out.parents:raise ValueError('New runtime outside source required')
    code=patch_runner((source/'leap_stereo.py').read_text())
    if not (source/'confidence_depth.py').is_file():raise ValueError('Qualified confidence-bearing runtime required')
    shutil.copytree(source,out,ignore=shutil.ignore_patterns('__pycache__','.git','.pytest_cache'))
    (out/'leap_stereo.py').write_text(code);shutil.copy2(Path(__file__).with_name('native.py'),out/'geometry_runtime.py')
    receipt=dict(scope='standard native BA frozen offline precision weights; not online VIO',
        source_runner_sha256=hashlib.sha256((source/'leap_stereo.py').read_bytes()).hexdigest(),
        prepared_runner_sha256=hashlib.sha256((out/'leap_stereo.py').read_bytes()).hexdigest(),
        geometry_runtime_sha256=hashlib.sha256((out/'geometry_runtime.py').read_bytes()).hexdigest())
    (out/'geometry-preparation.json').write_text(json.dumps(receipt,indent=2));return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    print(json.dumps(prepare(a.source,a.out),indent=2))


if __name__=='__main__':main()
