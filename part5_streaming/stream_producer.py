"""
Simulated producer: drops the chunk files one by one into the stream input
directory (HDFS if the cluster is up, otherwise a local folder), like an
upstream system exporting a new file of call records every few seconds.

    python part5_streaming/stream_producer.py --delay 5            # to HDFS
    python part5_streaming/stream_producer.py --local --delay 5    # to data/stream_input
"""
import argparse
import os
import shutil
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNKS = os.path.join(ROOT, "data", "stream_chunks")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=5.0)
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--hdfs-dir", default="/bank/stream/input")
    ap.add_argument("--with-late", action="store_true", help="send the late chunk at the end")
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(CHUNKS) if f.startswith("chunk_"))
    if args.with_late:
        files.append("late_chunk.csv")
    local_dir = os.path.join(ROOT, "data", "stream_input")
    if args.local:
        os.makedirs(local_dir, exist_ok=True)
    else:
        subprocess.run(["hdfs", "dfs", "-mkdir", "-p", args.hdfs_dir], check=True)

    for f in files:
        src = os.path.join(CHUNKS, f)
        if args.local:
            # write to a temp name then rename, so Spark never sees a half-written file
            tmp = os.path.join(local_dir, "." + f)
            shutil.copy(src, tmp)
            os.rename(tmp, os.path.join(local_dir, f))
        else:
            subprocess.run(["bash", "-c", f'cat "{src}" | hdfs dfs -put -f - {args.hdfs_dir}/{f}'], check=True)
        print(time.strftime("%H:%M:%S"), "sent", f, flush=True)
        time.sleep(args.delay)


if __name__ == "__main__":
    main()
