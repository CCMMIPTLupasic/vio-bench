"""Verify TWIG data parts from Github Releases and restore the original directory layout."""
import argparse
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with twig-data-*.zip files")
    parser.add_argument("--check", action="store_true", help="verify without writing")
    parser.add_argument("--experiment", action="append", help="only restore this folder, repeatable")
    args = parser.parse_args()
    expected = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        expected[name] = digest
    groups = {}
    with (ROOT / "data.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            path = Path(row["path"])
            if args.experiment and path.parts[0] not in args.experiment:
                continue
            target = (ROOT / path).resolve()
            if not target.is_relative_to(ROOT) or target == ROOT:
                raise ValueError(path)
            name = 'twig-data-%02d.zip' % int(row["part"])
            groups.setdefault(name, []).append((target, row["sha256"], int(row["bytes"])))
    if not groups:
        parser.error("No matching experiments")
    missing = [k for k in sorted(groups) if not (args.directory / k).is_file()]
    if missing:
        parser.error("Missing files: " + ", ".join(missing))
    count = 0
    for name in sorted(groups):
        part = args.directory / name
        if sha(part.read_bytes()) != expected[name]:
            raise ValueError(f"Bad checksum for {part}")
        with ZipFile(part) as archive:
            for path, digest, length in groups[name]:
                if archive.getinfo(digest).file_size != length:
                    raise ValueError(path)
                data = archive.read(digest)
                if sha(data) != digest:
                    raise ValueError(path)
                if not args.check:
                    if path.exists():
                        if sha(path.read_bytes()) != digest:
                            raise FileExistsError(path)
                    else:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with path.open('xb') as f:
                            f.write(data)
                count += 1
        print(name, "OK", flush=True)
    print("Verified", count, "files")


if __name__ == "__main__":
    main()
