"""Wait for the other replay worker before the isolated timing session."""
from pathlib import Path
import time,subprocess,sys
until=time.monotonic()+3600
while len(list(Path('smooth').glob('*.json')))<1536 and time.monotonic()<until:
    time.sleep(20)
print(time.ctime(),len(list(Path('smooth').glob('*.json'))),flush=True)
subprocess.run([sys.executable,'-B','pace.py'],check=True)
