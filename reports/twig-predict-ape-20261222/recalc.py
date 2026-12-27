from batch import *
if __name__=='__main__':
    batch(['local'])
    batch(['shared','experiment','sign','diagnosis','uncertain'])
    for job in [['analysis_rows.py'],['-m','pytest','-q','check.py']]+([['report.py']] if (root/'report.py').exists()else []):
        subprocess.run([sys.executable,*job],check=True,cwd=root)
