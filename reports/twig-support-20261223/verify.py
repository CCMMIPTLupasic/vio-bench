import csv
import numpy as np


def read(n):
    with open(n + ".csv") as f:
        return list(csv.DictReader(f))


assert len(read("winter")) == 12
for r in read("winter"):
    if r["tracker"] == "klt":
        assert abs(float(r["whole_step"]) - float(r["gt"])) < 0.005
    if r["tracker"] == "ct":
        assert float(r["whole_step"]) < 0.01
for r in read("consensus"):
    assert int(r["over3"]) == (int(r["n"]) if r["zone"] != "outside" else 0)
for r in read("neighbors"):
    if r["age"] == "5" and r["source"] == "klt":
        assert int(r["N"]) == 61
        assert float(r["early"]) < float(r["plane_early"]) < float(r["own"])
for r in read("tree"):
    if r["age"] == "5" and r["kind"] == "all" and r["zone"] in ("road", "trees"):
        assert (
            float(r["survived"]) > 0.8
            if r["zone"] == "road"
            else float(r["survived"]) < 0.05
        )
print("Verified both FoMo transitions and both Tree Tunnel clips")
