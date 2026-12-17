"""Validate Fan-in account identity and physical outbound references."""

from pathlib import Path
from tempfile import TemporaryDirectory


def merge_process(roster, episode, candidates, rich, columns):
    """Join the 7, 11 and 82 measures in roster order, using only account keys."""
    if len(columns) != 100 or len(set(columns)) != 100 or "account_id" in columns:
        raise ValueError("Expected 100 distinct model features without account_id")
    if list(rich.columns) != ["account_id", *columns[18:]]:
        raise ValueError("Expected keyed 82-column block. Rebuild unkeyed legacy files.")
    keys = roster["account_id"]
    if keys.isna().any() or not keys.is_unique:
        raise ValueError("Missing or duplicate roster key")
    result = roster[["account_id"]]
    for name, frame, fields in (
        ("episode", episode, columns[:7]),
        ("candidates", candidates, columns[7:18]),
        ("rich", rich, columns[18:]),
    ):
        ids = frame["account_id"]
        if ids.isna().any() or not ids.is_unique:
            raise ValueError(f"{name}: null or duplicate account")
        missing = (~keys.isin(ids)).sum()
        extra = (~ids.isin(keys)).sum()
        if missing or extra:
            raise ValueError(f"{name}: missing={missing}, extra={extra}")
        result = result.merge(
            frame[["account_id", *fields]],
            on="account_id",
            how="left",
            validate="one_to_one",
            sort=False,
        )
    return result


def check_links(db, scratch):
    """Compare witness and joined triples exactly, retaining shared outbound TXs.

    Partition by anchor to bound working memory. Hashes only route rows.
    Equality and multiplicity are checked on the original three keys.
    """
    invalid, expected = db.execute(
        """
        SELECT count(*) FILTER (WHERE account_id IS NULL OR anchor_txid IS NULL
            OR outbound_txids IS NULL OR len(outbound_txids) <> list_unique(outbound_txids)),
            coalesce(sum(len(outbound_txids)), 0)
        FROM w
    """
    ).fetchone()
    if (
        invalid
        or db.execute(
            """
        SELECT 1 FROM w GROUP BY anchor_txid HAVING count(*) > 1 LIMIT 1
    """
        ).fetchone()
    ):
        raise ValueError("Duplicate anchor or invalid outbound witness list")
    # Keep the number of simultaneously open partition files bounded. Store
    # witness lists separately and expand only the partition being checked.
    partitions = min(64, 1 + expected // 3000000)
    Path(scratch).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as directory:
        target = directory.replace("'", "''")
        for name, fields in (
            ("w", "outbound_txids"),
            ("links", "out_tx, valid_link"),
        ):
            db.execute(f"""
                COPY (
                    SELECT account_id, anchor_txid, {fields},
                           hash(anchor_txid) % {partitions} AS bucket
                    FROM {name}
                ) TO '{target}/{name}' (FORMAT PARQUET, PARTITION_BY (bucket))
            """)
        checked = 0
        root = Path(directory)
        keys = {p.name for p in (root / "w").glob("bucket=*")}
        actual = {p.name for p in (root / "links").glob("bucket=*")}
        if actual - keys:
            raise ValueError("Outbound links outside witness partitions")
        for key in sorted(keys):
            witness = str(root / "w" / key / "*.parquet")
            if key not in actual:
                if db.execute(
                    "SELECT 1 FROM read_parquet(?) WHERE len(outbound_txids)>0 LIMIT 1",
                    [witness],
                ).fetchone():
                    raise ValueError(f"Missing outbound links in {key}")
                continue
            rows, errors = db.execute("""
                WITH observed AS (
                    SELECT account_id, anchor_txid, list_sort(list(out_tx)) AS txs,
                           bool_or(valid_link IS NOT TRUE) AS bad
                    FROM read_parquet(?) GROUP BY account_id, anchor_txid
                )
                SELECT coalesce(sum(len(txs)),0), count(*) FILTER (
                    WHERE bad OR outbound_txids IS NULL
                       OR list_sort(outbound_txids) IS DISTINCT FROM coalesce(txs, [])
                )
                FROM read_parquet(?) FULL OUTER JOIN observed USING(account_id, anchor_txid)
            """, [str(root / "links" / key / "*.parquet"), witness]).fetchone()
            if errors:
                raise ValueError(f"{errors} anchors with missing, duplicate or invalid links in {key}")
            checked += rows
        if checked != expected:
            raise ValueError(f"Expected {expected} references, checked {checked}")
    return checked


def partitioned_outgroups(db, scratch, group_sql):
    """Freeze HI-Medium ledger joins once, verify every reference, then group by TX."""
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as directory:
        target = directory.replace("'", "''")
        written = db.execute(f"""
            COPY (
                SELECT *, hash(out_tx) % 32 AS part
                FROM links
            ) TO '{target}/snapshot' (FORMAT PARQUET, PARTITION_BY (part))
        """).fetchone()[0]

        # Discard the ledger query before either validation or aggregation.
        if not written:
            schema = db.execute("DESCRIBE links").fetchall()
            fields = ", ".join(f'"{col}" {kind}' for col, kind, *_ in schema)
            db.execute(f"CREATE TEMP TABLE empty_snapshot ({fields})")
        db.execute("DROP VIEW links")
        root = Path(directory) / "snapshot"
        parts = sorted(root.glob("part=*"))
        if written:
            db.execute(f"""
                CREATE TEMP VIEW links AS
                SELECT * FROM read_parquet('{target}/snapshot/part=*/*.parquet')
            """)
        else:
            db.execute("CREATE TEMP VIEW links AS FROM empty_snapshot")

        if written and db.execute("""
            SELECT 1 FROM links WHERE part IS DISTINCT FROM hash(out_tx) % 32 LIMIT 1
        """).fetchone():
            raise ValueError("Outbound transaction in the wrong partition")
        verified = check_links(db, scratch)
        if verified != written or db.execute("SELECT count(*) FROM links").fetchone()[0] != verified:
            raise ValueError("Snapshot row count differs from verified outbound references")

        # The same physical TX always hashes to one partition. Grouping uses the
        # original account and TX keys, never a hash as a substitute identity.
        if not parts:
            db.execute(group_sql)
        for i, part in enumerate(parts):
            path = str(part / "*.parquet")
            query = group_sql.replace("FROM links GROUP BY", "FROM read_parquet(?) GROUP BY")
            if i:
                query = query.replace("CREATE TEMP TABLE outgroup AS", "INSERT INTO outgroup ")
            db.execute(query, [path])
        total = db.execute("SELECT coalesce(sum(refs), 0) FROM outgroup").fetchone()[0]
        if total != verified:
            raise ValueError("Outbound group totals differ from verified references")
        db.execute("DROP VIEW links")
        return verified
