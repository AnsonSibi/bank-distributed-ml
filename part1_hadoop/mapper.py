#!/usr/bin/env python3
"""
MapReduce mapper for the bank marketing data (Hadoop Streaming).

Reads raw csv lines from stdin and emits one record per customer:

    <group key> \t <count=1> \t <subscribed 0/1> \t <balance> \t <duration>

The group key is chosen with the first command line argument so the same
mapper can answer several questions:
    job | marital | education | month | age_group | contact | poutcome
"""
import sys

COLUMNS = ["age", "job", "marital", "education", "default", "balance",
           "housing", "loan", "contact", "day", "month", "duration",
           "campaign", "pdays", "previous", "poutcome", "y"]
IDX = {c: i for i, c in enumerate(COLUMNS)}


def age_group(age):
    if age < 30:
        return "18-29"
    if age < 40:
        return "30-39"
    if age < 50:
        return "40-49"
    if age < 60:
        return "50-59"
    return "60+"


def main():
    key_col = sys.argv[1] if len(sys.argv) > 1 else "job"
    for line in sys.stdin:
        line = line.strip()
        if not line or line.startswith("age,"):   # skip header (it can land in any split)
            continue
        parts = line.replace('"', "").split(",")
        if len(parts) != len(COLUMNS):
            # malformed row -> count it with a hadoop counter instead of crashing the task
            sys.stderr.write("reporter:counter:BankData,MalformedRows,1\n")
            continue
        try:
            balance = int(parts[IDX["balance"]])
            duration = int(parts[IDX["duration"]])
            if key_col == "age_group":
                key = age_group(int(parts[IDX["age"]]))
            else:
                key = parts[IDX[key_col]]
        except (ValueError, KeyError):
            sys.stderr.write("reporter:counter:BankData,BadValues,1\n")
            continue
        subscribed = 1 if parts[IDX["y"]] == "yes" else 0
        sys.stderr.write("reporter:counter:BankData,ValidRows,1\n")
        print(f"{key}\t1\t{subscribed}\t{balance}\t{duration}")


if __name__ == "__main__":
    main()
