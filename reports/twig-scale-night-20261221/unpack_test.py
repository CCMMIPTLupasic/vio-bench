"""Re-run the primary experiment after extraction into a clean folder."""
import zipfile,hashlib,os,sys,subprocess,tempfile
from pathlib import Path
src=Path(__file__).resolve().parent
def run():
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        with zipfile.ZipFile(src/'TWIG-stereo-sources.zip') as ar:ar.extractall(base)
        for line in (base/'SHA256SUMS').read_text().splitlines():
            digest,f=line.split('  ',1)
            assert hashlib.sha256((base/f).read_bytes()).hexdigest()==digest,f
        work=base/src.name
        env=dict(os.environ,PYTHONPATH=str(base/'twig-disparity-20261220'),MPLCONFIGDIR=str(work/'.mpl'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
        def check(name,*args):
            print(name,flush=True)
            subprocess.run([sys.executable,'-B',name,*args],cwd=work,env=env,check=True)
        for name in ('release.py','validate_release.py','workspace_patch.py','turn_patch.py','candidate.py','panels.py','overview.py','breakdown.py','attitude.py','turn_budget.py','heading_sources.py','comparison.py','sand_trace.py','sand_explorer.py'):check(name)
        for f in ('TWIG-checkout.patch','TWIG-stereo-guard.patch','TWIG-turn.patch','TWIG-candidate.patch'):
            assert (src/f).read_bytes()==(work/f).read_bytes(),f
        draft='--draft' in sys.argv
        check('tables.py',*(['--basic'] if draft else []))
        check('report.py',*(['--draft'] if draft else []))
        check('check_pdf.py',*(['--draft'] if draft else []))
        if '--short' not in sys.argv:
            check('release_test.py')
            check('checkout_test.py')
            check('validate_turn.py')
            check('validate_candidate.py')
            check('tables.py',*(['--basic'] if draft else []))
        print('Archive verified',flush=True)
if __name__=='__main__':run()
