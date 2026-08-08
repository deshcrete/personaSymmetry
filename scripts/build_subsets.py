"""Extract (topic, theme) subsets from the SimpleStories parquet shards.

Writes one parquet + one jsonl per subset to data/subsets/. A `split` column is
added so train/test rows stay distinguishable after filtering.
"""

import glob
import os

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "SimpleStories", "data")
OUT = os.path.join(ROOT, "data", "subsets")

# (name, topic, theme, negate): negate=True keeps every theme *except* the one named.
SUBSETS = [
    ("sports_betrayal", "sports", "Betrayal", False),
    ("time_travel_betrayal", "time travel", "Betrayal", False),
    ("sports_not_betrayal", "sports", "Betrayal", True),
    ("time_travel_not_betrayal", "time travel", "Betrayal", True),
]


def shards():
    for split in ("train", "test"):
        for fp in sorted(glob.glob(os.path.join(DATA, f"{split}-*.parquet"))):
            yield split, fp


def extract(topic, theme, negate=False):
    parts = []
    for split, fp in shards():
        t = pq.read_table(fp)
        theme_mask = pc.equal(t["theme"], theme)
        if negate:
            theme_mask = pc.invert(theme_mask)
        mask = pc.and_(pc.equal(t["topic"], topic), theme_mask)
        sel = t.filter(mask)
        if sel.num_rows:
            sel = sel.append_column("split", pa.array([split] * sel.num_rows, pa.string()))
            parts.append(sel)
    return pa.concat_tables(parts)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, topic, theme, negate in SUBSETS:
        t = extract(topic, theme, negate)
        pq.write_table(t, os.path.join(OUT, f"{name}.parquet"), compression="zstd")
        t.to_pandas().to_json(
            os.path.join(OUT, f"{name}.jsonl"), orient="records", lines=True
        )
        n_train = pc.sum(pc.equal(t["split"], "train")).as_py()
        print(f"{name}: {t.num_rows} rows ({n_train} train, {t.num_rows - n_train} test)")


if __name__ == "__main__":
    main()
