"""Check keyed Fan-in assembly and anchor-to-outbound multiplicity offline."""

import ast
import json
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HELPERS = runpy.run_path(str(ROOT / "phase3_account_prioritization/rich_integrity.py"))
merge_process = HELPERS["merge_process"]
check_links = HELPERS["check_links"]


class AccountJoin(unittest.TestCase):
    def setUp(self):
        spec = json.loads((ROOT / "config/columns.json").read_text())
        self.cols = spec["HI-Small"]["fanin"]["G_A_P"][870:]
        self.roster = pd.DataFrame({"account_id": ["C", "B", "A"]})
        frame = pd.DataFrame({col: [i, None, i + 1] for i, col in enumerate(self.cols)})
        self.full = pd.concat([self.roster, frame], axis=1)
        self.blocks = [
            self.full[["account_id", *self.cols[i:j]]] for i, j in [(0, 7), (7, 18), (18, 100)]
        ]

    def test_shuffled(self):
        for seed in range(5):
            blocks = [b.sample(frac=1, random_state=seed + i) for i, b in enumerate(self.blocks)]
            actual = merge_process(self.roster, *blocks, self.cols)
            pd.testing.assert_frame_equal(actual, self.full, check_exact=True)

    def test_reject_bad_keys_and_schema(self):
        e, v, r = self.blocks
        for bad in [
            r.iloc[:2],
            r.iloc[[1, 1, 2]],
            r.assign(account_id=["C", "B", "X"]),
            r.assign(account_id=["C", None, "A"]),
            r.drop(columns="account_id"),
            r.iloc[:, ::-1],
            pd.concat([r, r.iloc[:1].assign(account_id="X")]),
        ]:
            with self.assertRaises(ValueError):
                merge_process(self.roster, e, v, bad, self.cols)
        with self.assertRaises(ValueError):
            merge_process(self.roster, e.iloc[:2], v, r, self.cols)
        with self.assertRaises(ValueError):
            merge_process(self.roster, e, v.iloc[:2], r, self.cols)


class OutboundLinks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = tmp.name
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute(
            """
            CREATE TABLE w(account_id VARCHAR, anchor_txid INT, outbound_txids INT[]);
            INSERT INTO w VALUES ('A',1,[3,4]),('A',2,[4]),('B',5,[]);
            CREATE TABLE links(account_id VARCHAR, anchor_txid INT, out_tx INT, valid_link BOOLEAN);
            INSERT INTO links VALUES ('A',2,4,true),('A',1,4,true),('A',1,3,true)
        """
        )

    def test_shared_and_empty(self):
        self.assertEqual(check_links(self.db, self.path), 3)
        self.db.execute("DELETE FROM links; DELETE FROM w WHERE account_id='A'")
        self.assertEqual(check_links(self.db, self.path), 0)

    def test_reject_corruption(self):
        for stmt in [
            "DELETE FROM links WHERE out_tx=3",
            "INSERT INTO links SELECT * FROM links LIMIT 1",
            "UPDATE links SET out_tx=4 WHERE out_tx=3",
            "UPDATE links SET anchor_txid=2 WHERE out_tx=3",
            "UPDATE links SET account_id='B' WHERE out_tx=3",
            "UPDATE links SET valid_link=false WHERE out_tx=3",
            "UPDATE w SET outbound_txids=[3,3] WHERE anchor_txid=1",
            "UPDATE w SET outbound_txids=NULL WHERE anchor_txid=1",
            "INSERT INTO w VALUES ('B',5,[])",
        ]:
            with self.subTest(stmt=stmt):
                self.db.execute("BEGIN")
                try:
                    self.db.execute(stmt)
                    with self.assertRaises(ValueError):
                        check_links(self.db, self.path)
                finally:
                    self.db.execute("ROLLBACK")


class MediumSnapshot(unittest.TestCase):
    """Exercise the production join and group SQL without reading a ledger."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = tmp.name
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        builder = ROOT / "phase3_account_prioritization/build_ocpm_rich_features.py"
        tree = ast.parse(builder.read_text())
        join = next(
            node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and node.value.startswith("CREATE TEMP TABLE links AS")
        )
        self.group = next(
            node.value.value for node in tree.body
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "outgroup_sql"
        )
        self.db.execute("""
            CREATE TABLE w AS SELECT 'F' account_id, i anchor_txid,
                [i + 1000, i + 1001] outbound_txids FROM range(100) t(i);
            CREATE TABLE owners AS SELECT 'A' account_id, 'E' entity;
            CREATE TABLE edge AS
                SELECT i txid, 'A' AS source, 'F' AS target, TIMESTAMP '2022-09-02' AS minute,
                       3.0 received, 'USD' rcurrency, 2.0 paid, 'USD' pcurrency
                FROM range(100) t(i)
                UNION ALL
                SELECT i, 'F', 'B', TIMESTAMP '2022-09-02' +
                       CASE WHEN i=1000 THEN INTERVAL 1 MINUTE ELSE INTERVAL 1 DAY END,
                       3.0, 'USD', 2.0, 'USD' FROM range(1000,1101) t(i)
        """)
        self.db.execute(join.replace("CREATE TEMP TABLE links", "CREATE TEMP VIEW joined"))

    def test_single_materialization(self):
        calls = []

        def record(tx):
            calls.append(tx)
            return tx

        self.db.create_function("record_tx", record, ["BIGINT"], "BIGINT", side_effects=True)
        self.db.execute(self.group.replace("FROM links", "FROM joined").replace(
            "TABLE outgroup", "TABLE baseline"
        ))
        self.db.execute("""
            CREATE TEMP VIEW links AS
            SELECT * REPLACE(record_tx(out_tx) AS out_tx) FROM joined
        """)
        self.assertEqual(HELPERS["partitioned_outgroups"](self.db, self.path, self.group), 200)
        self.assertCountEqual(calls, list(range(1000, 1100)) + list(range(1001, 1101)))
        stats = self.db.execute("""
            SELECT count(*), sum(refs), countif(refs=2), count(DISTINCT hash(out_tx)%32)
            FROM outgroup
        """).fetchone()
        self.assertEqual(stats[:3], (101, 200, 99))
        self.assertGreater(stats[3], 1)
        for a, b in [("baseline", "outgroup"), ("outgroup", "baseline")]:
            self.assertFalse(self.db.execute(f"FROM {a} EXCEPT ALL FROM {b}").fetchall())
        self.assertEqual(list(Path(self.path).iterdir()), [])

    def test_invalid_join_stops_before_aggregation(self):
        for change in [
            "DELETE FROM edge WHERE txid=1000",
            "INSERT INTO edge SELECT * FROM edge WHERE txid=1001",
            "UPDATE edge SET source='B' WHERE txid=1000",
            "UPDATE edge SET target='A' WHERE txid=1",
            "UPDATE edge SET minute=TIMESTAMP '2022-09-02' WHERE txid=1000",
            "UPDATE edge SET minute=TIMESTAMP '2022-09-03 00:01' WHERE txid=1001",
        ]:
            with self.subTest(change=change):
                self.db.execute("BEGIN")
                try:
                    self.db.execute(change)
                    self.db.execute("CREATE TEMP VIEW links AS FROM joined")
                    with self.assertRaises(ValueError):
                        HELPERS["partitioned_outgroups"](self.db, self.path, self.group)
                    self.assertNotIn(("outgroup",), self.db.execute("SHOW TABLES").fetchall())
                finally:
                    self.db.execute("ROLLBACK")

    def test_no_outbound(self):
        self.db.execute("UPDATE w SET outbound_txids=[]")
        self.db.execute("CREATE TEMP VIEW links AS FROM joined")
        self.assertEqual(HELPERS["partitioned_outgroups"](self.db, self.path, self.group), 0)
        self.assertFalse(self.db.execute("FROM outgroup").fetchall())


if __name__ == "__main__":
    unittest.main()
