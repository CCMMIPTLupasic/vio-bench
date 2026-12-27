from pathlib import Path
import subprocess,sys,os
env=dict(os.environ,PYTHONPATH=str(Path.home()/'vb/native-lk-e0b9-20261129/deps'),PYTHONDONTWRITEBYTECODE='1')
cmd="""import h5py,sys,cv2,requests
print(sys.version,h5py.version.version)
print(requests.get('https://m3ed-dist.s3.us-west-2.amazonaws.com/processed/car_forest_sand_1/car_forest_sand_1_data.h5',headers={'Range':'bytes=0-127'},timeout=14,stream=True).headers.get('Content-Range'))"""
subprocess.run([str(Path.home()/'mamba/envs/leap/bin/python'),'-c',cmd],env=env,check=True)
