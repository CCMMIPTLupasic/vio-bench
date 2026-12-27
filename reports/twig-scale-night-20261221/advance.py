from pathlib import Path
import sys,time,subprocess
if __name__=='__main__':
    todo=['ponds','city']
    end=time.time()+6*3600
    while todo and time.time()<end:
        for n in todo.copy():
            if not Path('double-'+n+'.csv').is_file():continue
            for name in ('fusion','hybrid','live','stream_check'):
                subprocess.run([sys.executable,'-B',name+'.py',n],check=True)
            todo.remove(n)
        if todo:time.sleep(60)
