"""One exploratory missing-depth initializer; never touches valid depth priors."""
import hashlib
import json
import shutil
from pathlib import Path

H = Path(__file__).resolve().parent
source = H / 'jobs/m3ed/all'
target = H / 'jobs/m3ed/far_init'
assert not target.exists(), 'Preserve every previous attempt'
entry = (source / 'entry.py').read_text()
needle = '        base_init_motion()\n'
assert entry.count(needle) == 1
assert 'disps = disp_retr(disps, dZ, kx).clamp(min=1e-3, max=10.0)' in entry
entry = entry.replace(needle, '''        # Exploratory initializer only: no extra measurement or precision.
        unknown = slam.dprior_w_[n * M:(n + 1) * M] <= 0
        slam.patches_[n, unknown, 2] = 1e-3
        slam.frontend_stats.setdefault('far_initialized_missing', 0)
        slam.frontend_stats['far_initialized_missing'] += int(unknown.sum())
        base_init_motion()
''')
compile(entry, 'far-entry.py', 'exec')
target.mkdir()
for name in ('case.json', 'temporal_depth_birth_only.py'):
    shutil.copyfile(source / name, target / name)
(target / 'entry.py').write_text(entry)
setup = json.loads((source / 'setup.json').read_text())
cmd = setup['command']
cmd[5] = str(target / 'entry.py')
cmd[cmd.index('--out') + 1] = str(target / 'full')
setup.update(variant='far_init', family='far_init', stage='2h-20261205', initialization_seed=0,
             hypothesis='Many missing birth depths are far. Initial rho=existing solver floor1e-3 may reduce initial translation leverage without fake metric measurement.',
             diff='Only missing-birth patch initial inverse depth becomes1e-3; no new prior, no change to valid stereo depth, source/target weights, cached tracks or gyro.',
             source_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                            for f in (target / 'entry.py', target / 'temporal_depth_birth_only.py', H / 'depth_policies.py')})
(target / 'setup.json').write_text(json.dumps(setup, indent=2))
(H / 'far-prepared.json').write_text(json.dumps(setup, indent=2))
print('Prepared far_init, no GPU use; queued after main stage only')
