"""
Turns bank.csv into a simulated live feed for Spark Streaming.

Every customer gets an id and an event_time: calls start at 09:00 on one day
and arrive every ~8 seconds on average (exponential gaps, like a real queue),
with a little jitter so some rows arrive slightly out of order.
The feed is cut into N chunk files (one file = one micro-batch when the
stream reads with maxFilesPerTrigger=1).

A separate 'late' chunk contains calls stamped 09:00-09:30 that only arrive
at the very end - used to show how the watermark drops late data.

    python part5_streaming/make_stream_chunks.py --chunks 20
"""
import argparse
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(n_chunks=20, seed=7, late_rows=60):
    rng = np.random.default_rng(seed)
    df = pd.read_csv(os.path.join(ROOT, "data", "raw", "bank.csv"))
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)          # random arrival order
    df.insert(0, "customer_id", [f"C{i:05d}" for i in range(1, len(df) + 1)])

    gaps = rng.exponential(scale=8.0, size=len(df))                            # seconds between calls
    jitter = rng.normal(0, 60, size=len(df))                                   # +- 1 min disorder
    start = pd.Timestamp("2026-06-01 09:00:00")
    df["event_time"] = (start + pd.to_timedelta(np.cumsum(gaps) + jitter, unit="s")).floor("s")

    out_dir = os.path.join(ROOT, "data", "stream_chunks")
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))

    late = df.sample(n=late_rows, random_state=seed).copy()
    late["customer_id"] = late["customer_id"] + "L"
    late["event_time"] = (start + pd.to_timedelta(rng.uniform(0, 1800, size=late_rows), unit="s")).floor("s")

    for i, part in enumerate(np.array_split(df, n_chunks), 1):
        part.to_csv(os.path.join(out_dir, f"chunk_{i:03d}.csv"), index=False)
    late.to_csv(os.path.join(out_dir, "late_chunk.csv"), index=False)

    print(f"{len(df)} events from {df.event_time.min()} to {df.event_time.max()}")
    print(f"{n_chunks} chunks of ~{len(df)//n_chunks} rows + 1 late chunk of {late_rows} rows in {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    main(args.chunks, args.seed)
