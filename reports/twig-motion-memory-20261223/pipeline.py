"""Camera motion plausibility conditional on previous short-track velocities."""

from check import load, pair
from mixture import fit, norm, prediction
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np


NAMES = ["winter", "summer", "m3ed"]


def fb(n):
    return 63.45581448 if n == "m3ed" else 29.449032


def save(name, rows):
    with open(name + ".csv", "w") as out:
        w = csv.DictWriter(out, rows[0])
        w.writeheader()
        w.writerows(rows)
