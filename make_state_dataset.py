#!/usr/bin/env python3
"""Ersetzt in einem bildfreien Datensatz observation.environment_state (x, y, yaw) durch (x, y, cos, sin)."""
import glob, json, sys
import numpy as np, pyarrow as pa, pyarrow.parquet as pq

root = sys.argv[1]
for f in sorted(glob.glob(f"{root}/data/**/*.parquet", recursive=True)):
    t = pq.read_table(f)
    es = np.array(t["observation.environment_state"].to_pylist(), dtype=np.float32)
    new = np.stack([es[:, 0], es[:, 1], np.cos(es[:, 2]), np.sin(es[:, 2])], 1).astype(np.float32)
    col = pa.FixedSizeListArray.from_arrays(pa.array(new.reshape(-1)), 4)
    i = t.schema.get_field_index("observation.environment_state")
    t = t.set_column(i, pa.field("observation.environment_state", pa.list_(pa.float32(), 4)), col)
    meta = dict(t.schema.metadata or {})
    if b"huggingface" in meta:
        h = json.loads(meta[b"huggingface"])
        ft = h["info"]["features"]["observation.environment_state"]
        ft["length"] = 4
        meta[b"huggingface"] = json.dumps(h).encode()
        t = t.replace_schema_metadata(meta)
    pq.write_table(t, f)
p = f"{root}/meta/info.json"
info = json.load(open(p))
info["features"]["observation.environment_state"].update(shape=[4], names=["t_x", "t_y", "t_cos", "t_sin"])
json.dump(info, open(p, "w"), indent=4)
print("ok")
