from pathlib import Path
import datetime,time
r=Path.home()/'vb/twig-calibration-20261216'
r.mkdir(exist_ok=True)
deadline=datetime.datetime.fromisoformat('2026-12-16T21:00:00+03:00').timestamp()
assert 1000<deadline-time.time()<43200
(r/'deadline').write_text(str(deadline))
print(deadline)
