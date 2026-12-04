"""Read-only checks requested in review: sensitivity to K, coverage of the 60k transaction lookups,
and the most frequent submitting accounts. Run from the project folder:  python k_check.py
Nothing is written; work.duckdb is opened read-only."""
import sys
from pathlib import Path
import duckdb, yaml

cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "config.yaml"))
d = cfg["detection"]
data = Path(cfg["paths"]["data_dir"])
P, H, PAY = int(d["min_prefix"]), int(d["payoff_horizon_blocks"]), float(d["payoff_min_usd"])
con = duckdb.connect((data / "work.duckdb").as_posix(), read_only=True)

have = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
src = "normal_win" if "normal_win" in have else "normal"
con.execute(f"""CREATE TEMP TABLE pc AS SELECT addr, count(*) n FROM (
                 SELECT from_addr addr FROM {src} UNION ALL SELECT to_addr FROM {src}) GROUP BY addr""")
con.execute(f"""CREATE TEMP TABLE m AS
    SELECT l.uid, l.block_number, l.actor, l.target, coalesce(pc.n, 0) AS n
    FROM best b JOIN low l ON l.uid = b.uid LEFT JOIN pc ON pc.addr = l.actor
    WHERE b.prefix_len >= {P}""")
con.execute(f"""CREATE TEMP TABLE pay AS      -- same rule as the build: payments within H blocks after a poisoning transfer
    SELECT target, actor, max(n) n, max(usd) usd FROM (
        SELECT m.uid, m.target, m.actor, m.n, sum(x.value_usd) usd
        FROM m JOIN normal x ON x.from_addr = m.target AND x.to_addr = m.actor
        WHERE x.uid > m.uid AND x.value_usd >= {PAY} AND x.block_number - m.block_number <= {H}
        GROUP BY 1, 2, 3, 4) GROUP BY 1, 2""")

print("1) Sensitivity to K (an actor with more than K own payments is excluded)")
print(f"{'K':>9} {'excluded actors':>16} {'labelled transfers':>19} {'incidents':>10} {'loss USD':>14}")
for K in [5, 10, 20, 50, 100, 1000, 10000, 10**9]:
    ex, lab = con.execute(f"SELECT count(DISTINCT actor) FILTER (WHERE n > {K}), count(*) FILTER (WHERE n <= {K}) FROM m").fetchone()
    inc, usd = con.execute(f"SELECT count(*), coalesce(sum(usd), 0) FROM pay WHERE n <= {K}").fetchone()
    print(f"{('none' if K == 10**9 else K):>9} {ex:>16,} {lab:>19,} {inc:>10,} {usd:>14,.0f}")

print("\n2) Own-payment counts of lookalikes in loss incidents (K = 20 kept these)")
print(con.execute("SELECT n AS own_payments, count(*) AS incidents FROM pay WHERE n <= 20 GROUP BY 1 ORDER BY 1").df().to_string(index=False))
print("   Excluded actors with the most own payments:")
print(con.execute("""SELECT left(actor, 10) || '…' || right(actor, 4) AS actor, max(n) AS own_payments, count(*) AS matched_transfers
                     FROM m WHERE n > 20 GROUP BY actor ORDER BY own_payments LIMIT 10""").df().to_string(index=False))

ds = (data / "dataset.parquet").as_posix()
tot, cov = con.execute(f"""WITH t AS (SELECT tx_hash, count(*) c FROM read_parquet('{ds}') WHERE label = 1 GROUP BY 1),
                             r AS (SELECT c, row_number() OVER (ORDER BY c DESC, tx_hash) rn FROM t)
                           SELECT sum(c), sum(c) FILTER (WHERE rn <= {int(cfg['attribution']['max_tx_enrich'])}) FROM r""").fetchone()
print(f"\n3) The looked-up transactions cover {cov:,} of {tot:,} poisoning transfers ({100 * cov / tot:.1f}%)")

ti = data / "results" / "tx_info.parquet"
if ti.exists():
    print("\n4) Most frequent submitting accounts (tx.from) and called contracts (tx.to) among looked-up transactions")
    print(con.execute(f"SELECT tx_from, count(*) n FROM read_parquet('{ti.as_posix()}') GROUP BY 1 ORDER BY 2 DESC LIMIT 10").df().to_string(index=False))
    print(con.execute(f"SELECT tx_to, count(*) n FROM read_parquet('{ti.as_posix()}') GROUP BY 1 ORDER BY 2 DESC LIMIT 10").df().to_string(index=False))

inc = data / "incidents.parquet"
print("\n5) Loss incidents (from the build)")
print(con.execute(f"""SELECT count(*) n, round(sum(payoff_usd)) total_usd, round(median(payoff_usd)) median_usd,
                             round(max(payoff_usd)) max_usd FROM read_parquet('{inc.as_posix()}')""").df().to_string(index=False))
if ti.exists():
    print("\n6) Distinct submitting accounts among looked-up transactions:",
          con.execute(f"SELECT count(DISTINCT tx_from) FROM read_parquet('{ti.as_posix()}')").fetchone()[0])