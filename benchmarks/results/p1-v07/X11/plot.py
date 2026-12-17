"""Summarize explicit assertion states and unexecuted file references separately."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_common import plt, save

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, default=Path(__file__).with_name("data.csv"))
p.add_argument("--output", type=Path, default=Path(__file__).parent)
a = p.parse_args()
with a.data.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
counts = Counter()
for row in rows:
    counts[row["status"]] += 1 if row["status"] == "unexecuted" else int(float(row["count"]))
states = ["passed", "failed", "broken", "skipped", "unexecuted"]
fig, axes = plt.subplots(1, 2)
axes[0].bar(states[:4], [counts[s] for s in states[:4]])
axes[0].set(title="KrakeNN recorded assertions", ylabel="Count")
axes[0].tick_params(axis="x", labelrotation=45)
axes[1].bar(["unexecuted"], [counts["unexecuted"]])
axes[1].set(title="Suite file references", ylabel="Count of unvisited files/processes")
save(fig, a.output)
