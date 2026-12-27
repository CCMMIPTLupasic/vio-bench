"""Diagnostic ranking with the same number of flags in each sequence."""

from pathlib import Path
import numpy as np
from risk import points
from study import save


def compare(start, end):
    out = []
    for path in sorted(Path("calc").glob("*-first" + str(start) + ".npz")):
        group = path.stem.split("-")[0]
        data = points(path, start, end)
        e = data["error"]
        bad = e > 0.2
        for method, r in data.items():
            if "error" in method:
                continue
            for pct in [10, 20, 30]:
                take = np.argsort(-r, kind="stable")[: round(len(e) * pct / 100)]
                out.append(
                    dict(
                        start=start,
                        end=end,
                        group=group,
                        method=method,
                        pct=pct,
                        N=len(e),
                        flag=len(take),
                        bad=bad.sum(),
                        caught=bad[take].sum(),
                    )
                )
    return out


if __name__ == "__main__":
    rows = sum([compare(a, b) for a, b in [(2, 4), (2, 6), (4, 6)]], [])
    for group in ["car", "spot"]:
        for method in sorted(set(r["method"] for r in rows)):
            selected = [
                r
                for r in rows
                if r["method"] == method
                and (r["group"].startswith("spot") == (group == "spot"))
                and r["group"] not in ["car", "spot"]
            ]
            for start, end, pct in sorted(
                set((r["start"], r["end"], r["pct"]) for r in selected)
            ):
                subset = [
                    r
                    for r in selected
                    if (r["start"], r["end"], r["pct"]) == (start, end, pct)
                ]
                rows.append(
                    dict(
                        start=start,
                        end=end,
                        group=group,
                        method=method,
                        pct=pct,
                        **{
                            k: sum(r[k] for r in subset)
                            for k in ["N", "flag", "bad", "caught"]
                        },
                    )
                )
    save("budget", rows)
