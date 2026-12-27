from pathlib import Path
src=Path('../src/joint/motion_groups.py').read_text()
a=src[src.index('def screen_weights'):]
a=a.replace('def fit_groups(pair, K, width, height):\n    seed, valid = initial_pose(pair, K)','def fit(pair, K, width, height, seed, metric_points):\n    valid = seed is not None')
a=a.replace('return np.ones(n), seed, False','return None')
a=a.replace('return membership, T, bool(split)','return membership, T, bool(split), max(l1,l2-2*np.log(n)), r1[:,0], l1, l2')
Path("models.py").write_text('"""Paired robust translation likelihoods. Based on TWIG native_joint/motion_groups.py."""\nimport numpy as np\n\n'+a)
