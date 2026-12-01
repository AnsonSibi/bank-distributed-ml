"""
Small HiveQL runner: sends every statement of a .hql file to HiveServer2
(thrift, localhost:10000) and prints the result sets as tables.

    python part2_hive/run_hql.py part2_hive/01_create_tables.hql
    python part2_hive/run_hql.py part2_hive/02_analysis_queries.hql

The same .hql files also run unchanged with beeline:
    beeline -u jdbc:hive2://localhost:10000 -f part2_hive/02_analysis_queries.hql
"""
import getpass
import os
import re
import sys
import time

import pandas as pd
from pyhive import hive

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def connect(host="localhost", port=10000, database="default"):
    return hive.connect(host=host, port=port, auth="NOSASL",
                        username=getpass.getuser(), database=database)


def split_statements(text):
    """Remove -- comments and split on ';' that ends a statement."""
    lines = []
    for line in text.splitlines():
        # strip comments but keep '--' inside quotes (we do not have any)
        line = re.sub(r"--.*$", "", line)
        if line.strip():
            lines.append(line)
    body = "\n".join(lines)
    return [s.strip() for s in body.split(";") if s.strip()]


def run_sql(cursor, sql, show=True, max_rows=50):
    """Run one statement, return a DataFrame (or None for DDL)."""
    start = time.time()
    cursor.execute(sql)
    took = time.time() - start
    df = None
    if cursor.description:
        cols = [d[0].split(".")[-1] for d in cursor.description]
        df = pd.DataFrame(cursor.fetchall(), columns=cols)
    if show:
        first = " ".join(sql.split())[:110]
        print(f"\nhive> {first}{'...' if len(first) == 110 else ''}")
        if df is not None:
            print(df.head(max_rows).to_string(index=False))
            print(f"({len(df)} rows, {took:.1f}s)")
        else:
            print(f"OK ({took:.1f}s)")
    return df


def run_file(path, cursor=None):
    cursor = cursor or connect().cursor()
    with open(path) as f:
        statements = split_statements(f.read())
    results = []
    for stmt in statements:
        try:
            results.append(run_sql(cursor, stmt))
        except Exception as exc:          # keep going so one bad query does not stop the file
            print(f"\nhive> {stmt[:80]}\nFAILED: {exc}")
            results.append(None)
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python run_hql.py <file.hql>")
    run_file(os.path.abspath(sys.argv[1]))
