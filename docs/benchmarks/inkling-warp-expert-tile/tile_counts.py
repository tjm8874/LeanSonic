"""Summarize observed expert counts and quantify effects of alternate tile widths."""
import gzip
import json
import statistics
import sys
from pathlib import Path

rows = []
for line in Path(sys.argv[1]).read_text().splitlines():
    if not line.startswith("EXPERT_COUNTS "):
        continue
    _, layer, fields = line.split(" ", 2)
    counts = json.loads(fields)
    assert len(counts) == 128 and sum(counts) == 8192 and min(counts) >= 0
    rows.append(dict(layer=int(layer), counts=counts))
assert len(rows) == 4 * 44
assert all([r["layer"] for r in rows[i:i + 44]] == [r["layer"] for r in rows[:44]] for i in range(0,len(rows),44))

widths = {}
for width in (32, 64, 96, 128, 160):
    live = []
    for row in rows:
        for count in row["counts"]:
            live.extend(min(width, count-first) for first in range(0, count, width))
    launched = len(rows) * (128 + (8192 + width - 1) // width)
    widths[width] = dict(launched_y_tiles=launched, nonempty_y_tiles=len(live),
                         idle_y_tiles=launched-len(live), full_tiles=live.count(width),
                         at_most_64=sum(x<=64 for x in live), mean_live=statistics.mean(live),
                         occupied_fraction=sum(live)/(len(live)*width))
counts = [v for r in rows for v in r["counts"]]
result = dict(fixtures_sha256="6469a66835ff5b252fc9d3c1d2f91263a2234346bce642902aabf9b83e994150",
              release="aa4d429", input_rows=1024, visits_per_fixture=44, experts=128,
              max_expert_rows=max(counts), zero_expert_visits=counts.count(0),
              widths=widths, captures=rows)
Path(sys.argv[2]).write_bytes(gzip.compress(json.dumps(result,separators=(",",":")).encode(),mtime=0))
print(json.dumps(widths,indent=2))
