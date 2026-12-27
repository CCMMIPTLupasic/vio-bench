from pathlib import Path
import zipfile
with zipfile.ZipFile('../night/stage_sand.zip') as z:files={k:z.read(k) for k in z.namelist()}
s=files['sand.py'].decode().replace('car_forest_sand_1','car_urban_day_ucity_small_loop').replace("root/'sand","root/'city")
s=s.replace("  ts=np.array(o['imu/ts'])","  stamps=stamps[5400:8400]\n  ts=np.array(o['imu/ts'])").replace('selected=np.arange(0,len(stamps),3)','selected=np.arange(5400,8400,3)').replace('times=stamps[selected]','times=stamps[::3]')
s=s.replace("   gtpose=", "   gtpose=")
files['sand.py']=s.encode()
with zipfile.ZipFile('stage_city.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k,v in files.items():z.writestr(k,v)
Path('stage_city.py').write_text(Path('stage_sand.py').read_text().replace('m3ed-sand','m3ed-city'))
