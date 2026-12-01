#!/usr/bin/env python3
"""
Map-only cleaning job (no reducer) - a small ETL step on HDFS.

* drops the header line and malformed rows
* trims quotes / spaces, lower-cases the categorical values
* adds two derived columns: age_group and was_contacted_before (pdays != -1)
* converts the target y to 1/0
* writes tab separated text that the Hive external table in part 2 reads
"""
import sys

N_COLS = 17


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


for line in sys.stdin:
    line = line.strip()
    if not line or line.startswith("age,"):
        continue
    p = [x.strip().strip('"').lower() for x in line.split(",")]
    if len(p) != N_COLS:
        sys.stderr.write("reporter:counter:Clean,Dropped,1\n")
        continue
    try:
        age = int(p[0])
        int(p[5]); int(p[9]); int(p[11]); int(p[12]); pdays = int(p[13]); int(p[14])
    except ValueError:
        sys.stderr.write("reporter:counter:Clean,Dropped,1\n")
        continue
    y = "1" if p[16] == "yes" else "0"
    contacted_before = "1" if pdays != -1 else "0"
    sys.stderr.write("reporter:counter:Clean,Kept,1\n")
    print("\t".join(p[:16] + [y, age_group(age), contacted_before]))
