from pathlib import Path
import json
r=Path.home()/'vb'
d=r/'balanced-20261213/balanced'
print((d/'config.json').read_text()[:1000])
print((r/'joint-native-packet-20261212/measurement.json').read_text()[:600])
print((r/'talk-live-v2/park/command.json').read_text()[:1800])
print((r/'talk-live-v2/park/plan.json').read_text()[:1300])
p=r/'track-geometry-20261211-090236/captures/m3ed/vo/track_cache'
print([x.name for x in sorted(p.glob('*'))[:8]])
print((p/'manifest.json').read_text()[:400])
print([str(x.relative_to(d)) for x in d.glob('**/revision_model.py')])
