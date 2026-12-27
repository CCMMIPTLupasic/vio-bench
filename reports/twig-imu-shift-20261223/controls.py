from experiment import ROUTES, task, save
from state import estimate, bank, np
from concurrent.futures import ProcessPoolExecutor


def one(n):
    a = bank(n)[1]
    controls = []
    for name in ["short", "long", "fixed", "prior", "injneg", "injpos", "no_bias"]:
        idx = {"injneg": -1, "injpos": 1}.get(name, 0)
        data = bank(n, idx)
        size = {"short": 20, "long": 30}.get(name, 25)
        shift, rows = estimate(
            data, "inertial", size=size, allow_bias=name != "no_bias"
        )
        if name == "fixed":
            shift[:] = -0.2
        if name == "prior":
            # Directional placebo. Keep the same information and accumulated uncertainty,
            # replace measurements with the same constant negative offset on every route.
            shift, rows = estimate(data, "inertial", override=-0.25)
        np.save("logs/" + n + "-" + name, shift + idx * 0.25)
        controls.append(name)
    if n == "klt-city" or "spot" in n:
        for mode in ("full", "inertial"):
            shift, _ = estimate(bank(n), mode)
            np.save("logs/" + n + "-" + mode, shift)
            controls.append(mode)
    if "spot" in n:
        controls = ["full", "inertial"]
    return task((n, controls, "control"))


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        save("control", sum(pool.map(one, ROUTES), []))
