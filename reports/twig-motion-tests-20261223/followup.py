from cases import *
from stats import read

if __name__ == "__main__":
    rows = []
    tests = []
    for n in ("winter", "summer"):
        a = load(n)
        base = np.load("velocity/" + n + "_individual.npy")
        for f in sorted(Path("inputs").glob(n + "_*.npz")):
            r, g, ct, lk, h = scene(a, n, f, base, keep=True)
            rows.append(r)
            if r["packet"] in POLYGONS and r["k"] == 10:
                tests += stress(a, r, ct, lk, h, keep=True)
    save("pairs_individual", rows)
    save("stress_individual", tests)
    for k in ("short", "estimate", "step0", "step1"):
        x = np.array([r[k] for r in rows])
        y = np.array([float(r[k]) for r in read("pairs")])
        print(k, np.isclose(x, y, equal_nan=True).sum())
    for name in sorted(set(r["case"] for r in tests)):
        print(
            name,
            sum(r["status"] == "ok" for r in tests if r["case"] == name),
            sum(r["status"] == "ok" for r in read("stress") if r["case"] == name),
        )
