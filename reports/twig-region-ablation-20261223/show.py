import csv

rows = list(csv.DictReader(open("summary.csv")))
if __name__ == "__main__":
    data = {(r["scene"], r["method"]): r for r in rows}
    for model in dict.fromkeys(r["method"].split("_")[0] for r in rows):
        print(f"{model:10}", end=" ")
        for scene in ("winter", "summer", "m3ed"):
            for tag in ("", "_startH"):
                r = data[scene, model + tag if model != "h0" else model]
                print("%5.2f(%2d)" % (float(r["mae_mm"]), int(r["gross"])), end=" ")
            print("|", end=" ")
        print()
    samples = list(csv.DictReader(open("window_summary.csv")))
    for name in list(samples[0])[3:]:
        print(f"{name:17}", " ".join("%6.2f" % float(r[name]) for r in samples))
