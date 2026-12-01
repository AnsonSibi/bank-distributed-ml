#!/usr/bin/env python3
"""
Reducer (and combiner) for the bank marketing MapReduce job.

Hadoop sorts the mapper output by key, so all values of one key arrive
together. We sum count / subscribed / balance / duration per key.

    --combine : emit partial sums in the SAME format as the mapper, so it can
                run on the map side and shrink the data that is shuffled.
    (default) : emit the final aggregate:
                key, customers, subscribed, subscription_rate_%, avg_balance, avg_duration
"""
import sys


def emit(key, n, yes, bal, dur, combine):
    if key is None:
        return
    if combine:
        print(f"{key}\t{n}\t{yes}\t{bal}\t{dur}")
    else:
        print(f"{key}\t{n}\t{yes}\t{100.0 * yes / n:.2f}\t{bal / n:.2f}\t{dur / n:.2f}")


def main():
    combine = "--combine" in sys.argv
    cur, n, yes, bal, dur = None, 0, 0, 0, 0
    for line in sys.stdin:
        try:
            key, c, s, b, d = line.rstrip("\n").split("\t")
            c, s, b, d = int(c), int(s), int(b), int(d)
        except ValueError:
            continue
        if key != cur:
            emit(cur, n, yes, bal, dur, combine)
            cur, n, yes, bal, dur = key, 0, 0, 0, 0
        n += c
        yes += s
        bal += b
        dur += d
    emit(cur, n, yes, bal, dur, combine)


if __name__ == "__main__":
    main()
