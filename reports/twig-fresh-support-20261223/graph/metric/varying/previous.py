from evaluate import *


def previous():
    a = source()
    p = a["live"]
    n = len(p) - 1
    with open(HERE.parent / "full_blocks.csv") as f:
        rows = list(csv.DictReader(f))
    center = np.array([(int(r["begin"]) + int(r["end"])) / 2 for r in rows])
    B = np.stack(
        [np.interp(np.arange(n) + 0.5, center, row) for row in np.eye(len(center))], 1
    )
    estimate = np.array([float(r["factor"]) for r in rows])
    out = []
    for w in [0, 0.1, 1]:
        out.append(assess(a, multiplier(p, B, estimate, w), str(w)))
    save("previous", out)


if __name__ == "__main__":
    previous()
