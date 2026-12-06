"""Preregister a bounded optional physical-depth hypothesis before any launch."""
from pathlib import Path
import json
import yaml

R = Path(__file__).resolve().parents[2]
D = R / 'results/depth-research-2h-20261205'
g = json.loads((D / 'grant.json').read_text())
for mode in ('smoke', 'full'):
    node = dict(review='draft', author='codex', date='2026-12-05', status='planned',
                parent='exp/depth5h-m3ed-all-full-20261204',
                config=dict(where='Existing sshgpu RTX5060Ti,torch2.8cu128,private driver580.178.04,tmpfs',
                            data='M3ED corrected +1.5px opticalZ; 1027frames' if mode=='full' else 'M3ED same first12s',
                            cam='Immutable cachedSuperPoint/CoTracker3; recorded native depth; no NN/tracker inference',
                            imu='Live past-only gyroheading; accelerometerOFF; no BA inertial factors',
                            method='all target-depth policy; missing birth initialized rho=1e-3, existing solver lower clamp. Valid metric priors and all factor weights untouched; no extra depth prior',
                            seed='Global/frontend0,initial missing-depth0; initializer overrides only rho lacking birth precision',
                            hypothesis='Far landmarks are common among missingbirth; weak initial translation leverage might reduce scale contamination; finite solverfloor approximation, not exact infinite landmark',
                            eval='Full trajectory APE RMSE oneglobalSE3scale1;1191sameGT; original all22.1837645m and drop/late contextual controls;n1; noGT tuning',
                            code='tools/depth_research_2h/prepare_far.py one audited insertion; generatedentry/setup SHA archived; same runtime/job.py logging',
                            limits='Only after six Park/Garden + main Terra queue;>=480s beforeGPUsoftstop for smoke,>=240s beforefull. Hard '+g['deadline_UTC']+' reserve600s; no paidresources',
                            runtime='Cached BA+gyro wall/record,p50/p95,RAM,allocated/reserved,own/deviceGPU,foreignload logged',
                            clearml='Perjob depth-research2h/m3ed/far_init/{mode}/20261205,parameters+bundle+metricsJSON'),
                raw=[dict(kind='source',uri='proj://tools/depth_research_2h/prepare_far.py'),
                     dict(kind='grant',uri='proj://results/depth-research-2h-20261205/grant.json')])
    path = R / 'kg/nodes/exp' / f'depth2h-m3ed-far-init-{mode}-20261205.md'
    assert not path.exists()
    text = '---\n' + yaml.safe_dump(node, allow_unicode=True, sort_keys=False) + '---\nOptional exploratory test; never preempts registered primary jobs. No depth measurement invented.\n'
    assert len(text.encode()) <= 3000
    path.write_text(text)
print('Registered two optional jobs before launch')
