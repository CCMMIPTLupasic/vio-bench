"""Restore source snapshots only; never launch a process or overwrite changes."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True,help='Existing project root')
    args=parser.parse_args();root=args.root.resolve();base=Path(__file__).resolve().parent
    entries=json.loads((base/'source-manifest.json').read_text())['frozen_restore']
    pending=[]
    for row in entries:
        source=(base/row['published']).resolve();target=(root/row['restore_to']).resolve()
        if not source.is_relative_to(base) or not target.is_relative_to(root):raise ValueError('Path outside source/project root')
        data=source.read_bytes()
        if hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Source hash mismatch: '+str(source))
        if target.exists() and target.read_bytes()!=data:raise FileExistsError('Refusing to overwrite: '+str(target))
        pending.append((target,data))
    for target,data in pending:
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.write_bytes(data)
    print('Verified/restored',len(pending),'source snapshots; no experiment launched')


if __name__=='__main__':main()
