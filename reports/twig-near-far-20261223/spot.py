import numpy as np
from depth import evaluate, load
from experiment import task, save
from pool import pool
from concurrent.futures import ProcessPoolExecutor


def check(n):
    rows = task((n, ["ref"], "spot_ref"))
    v = evaluate(load(n), "clean")
    imu = np.load("logs/" + n + "-ref.npy")
    _, b = pool(v, imu)
    np.save("logs/" + n + "-pool", b)
    rows += task((n, ["pool"], "spot_pool"))
    for r in rows:
        r.update(active=np.mean(b != 0), pairs=np.isfinite(v[:, :, 3:, 0]).sum())
    assert rows[0]["checksum"] == rows[1]["checksum"]
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as workers:
        save("spot", sum(workers.map(check, ["klt-spot_easy", "klt-spot_hard"]), []))
