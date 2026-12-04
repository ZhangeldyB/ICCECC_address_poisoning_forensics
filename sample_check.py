"""Draw a random sample of test-period transfers for an independent check against block-explorer labels.
Half are model alarms (score at or above the threshold), half are not. Run after `train`:
    python sample_check.py            -> data/results/independent_sample.csv
Nothing else is changed. The sample contains addresses: do not publish it."""
import json
import sys
from pathlib import Path

import duckdb
import yaml

N_PER_GROUP = 100
SEED = 20261205

cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "config.yaml"))
data = Path(cfg["paths"]["data_dir"])
res = data / "results"
thr = json.loads((res / "model_meta.json").read_text())["threshold"]
pred, ds = (res / "test_predictions.parquet").as_posix(), (data / "dataset.parquet").as_posix()

con = duckdb.connect()
con.execute(f"SELECT setseed({(SEED % 1000) / 1000})")
df = con.execute(f"""
    WITH t AS (
        SELECT p.uid, p.score, p.label, d.actor, d.target, d.tx_hash, d.value_usd, d.is_zero,
               p.score >= {thr} AS alarm
        FROM read_parquet('{pred}') p JOIN read_parquet('{ds}') d USING (uid)),
    one AS (   -- one transfer per actor, so the sample covers distinct addresses
        SELECT * FROM t QUALIFY row_number() OVER (PARTITION BY actor ORDER BY hash(uid)) = 1),
    r AS (SELECT *, row_number() OVER (PARTITION BY alarm ORDER BY hash(uid + {SEED})) rn FROM one)
    SELECT CASE WHEN alarm THEN 'alarm' ELSE 'no_alarm' END AS grp, actor, target, tx_hash,
           label AS weak_label, round(score, 4) AS score, value_usd, is_zero
    FROM r WHERE rn <= {N_PER_GROUP} ORDER BY grp, score DESC""").df()
out = res / "independent_sample.csv"
df.to_csv(out, index=False)
print(f"Threshold {thr:.3f}. Wrote {len(df)} rows to {out}")
print(df.groupby(["grp", "weak_label"]).size().to_string())
