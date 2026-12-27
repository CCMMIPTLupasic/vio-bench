import shutil
from pathlib import Path
print(shutil.disk_usage('/dev/shm'));print(shutil.disk_usage(Path.home()))
