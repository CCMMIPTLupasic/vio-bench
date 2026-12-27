from pathlib import Path
import zipfile,tempfile,hashlib,sys,subprocess,os
with tempfile.TemporaryDirectory() as root:
    with zipfile.ZipFile('TWIG-anchors.zip') as archive:archive.extractall(root)
    root=Path(root)
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1);assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
    for cmd in ['analyze','overview','validate','reproduce','spatial','evidence']:
        print(cmd,flush=True)
        subprocess.run(['sh','-c','. ./setup.sh && "$1" "$2"','sh',sys.executable,cmd+'.py'],cwd=root,check=True)
    for f in ['metrics','summary','probe','spatial','matched','lidar','range']:
        assert (root/(f+'.csv')).read_bytes()==Path(f+'.csv').read_bytes(),f
    print('archive OK',flush=True)
