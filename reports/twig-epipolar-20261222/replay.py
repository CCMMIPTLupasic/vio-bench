from batch import *
def command(cwd,*args):
    subprocess.run([sys.executable,*args],cwd=cwd,check=True)
if __name__=='__main__':
    batch(['local'])
    command(root/'first','../calibrate.py')
    batch(['run'])
    command(root,'summarize.py')
    command(root,'-m','pytest','-q','check.py')
