"""Bound the user-authorized follow-up and stage infrastructure without GPU work."""
import datetime,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-mechanism-ablation-20261205';D.mkdir(exist_ok=True)
assert not (D/'grant.json').exists(),'Never reset a live budget'
start=datetime.datetime(2026,12,5,11,30,19,tzinfo=datetime.timezone.utc);end=start+datetime.timedelta(hours=2)
grant=dict(start_UTC=start.isoformat(),deadline_UTC=end.isoformat(),deadline_unix=end.timestamp(),GPU_reserve_s=600,authorization='User 05Dec: asks nextsteps and says делай after explicit proposal to separate Terra initialization/prior and M3ED range/geometry order. ExistingGPU VM already authorized. No new paidresources.',operator_limits='Conservative2h wall cap from firstinspection,2700s/job,serialourGPU,10min finalreserve; this is operator budget,not a new user-stated deadline.',priority=['M3ED native,raw-range-expanded,geometry-first','Terra2x2 directNNassignment/persistentprior,seed0','RepeatTerra2x2 seed1 onlyif>=40min beforeGPUsoftstop'],constraints='SameSPCT3cache; no newtracker inference; accelOFF; Scout excluded; oneglobalSE3scale1,oncommonGT; perjobClearML; originaloutputs preserved; no systemdriver/shareddata changes')
(D/'grant.json').write_text(json.dumps(grant,indent=2))
base='/dev/shm/vio-mechanism-andrey-20261205';H=base+'/experiment'
(D/'paths.json').write_text(json.dumps(dict(remote_base=base,remote_H=H,remote_alias='~/vb/depth-mechanism-ablation-20261205'),indent=2))
out=D/'runtime';out.mkdir(exist_ok=True)
keeper=(R/'tools/depth_research_2h/driver_keeper.py').read_text().replace('/dev/shm/vio-depth2h-andrey-20261205',base)
(out/'driver_keeper.py').write_text(keeper)
print(json.dumps(dict(deadline=grant['deadline_UTC'],runtime=str(out),remote_H=H)))
