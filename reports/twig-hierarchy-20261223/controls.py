from experiment import task, save
from concurrent.futures import ProcessPoolExecutor

if __name__ == "__main__":
    args = [
        ("klt-m3ed", ["base", "centre", "both", "pair_cross"], "transfer"),
        ("klt-spot_easy", ["pair_cross"], "transfer"),
        ("klt-spot_hard", ["pair_cross"], "transfer"),
        ("m3ed", ["zero"], "transfer"),
    ]
    with ProcessPoolExecutor(3) as pool:
        save("transfer", sum(pool.map(task, args), []))
