"""Check local crawl progress and submit the next pull when Slurm is idle."""

import argparse
import getpass
import shlex
import subprocess
import sys
import time
from pathlib import Path

from pyarrow.parquet import read_metadata

from clubfm.data.sources.common_crawl import DEFAULT_CRAWL

REPO = Path(__file__).resolve().parents[1]
JOB_NAME = "common-crawl-40b"


def check(output_dir, crawl, target):
  destination = output_dir / crawl
  shards = sorted(destination.glob("*.parquet"))
  if [path.stem for path in shards] != [f"{index:06d}" for index in range(len(shards))]:
    raise ValueError(f"Missing or unexpected shard in {destination}")
  total = sum(int(read_metadata(shard).metadata[b"tokens_with_eos"]) for shard in shards)
  print(f"{total:,}/{target:,} tokens in {len(shards)} shards", flush=True)
  if total >= target:
    return True

  active = subprocess.check_output(
    ["squeue", "-h", "-u", getpass.getuser(), "-n", JOB_NAME, "-o", "%i %T"], text=True
  ).strip()
  if active:
    print(f"Pull already scheduled: {active}", flush=True)
    return False

  pull = [
    "flock", "-n", str(destination / ".pull.lock"),
    sys.executable, "-u", str(REPO / "scripts/pull_common_crawl.py"),
    "--output-dir", str(output_dir), "--crawl", crawl,
    "--start-index", str(len(shards)), "--tokens", str(target - total),
  ]
  job_id = subprocess.check_output([
    "sbatch", "--parsable", f"--job-name={JOB_NAME}", "--partition=batch",
    "--cpus-per-task=4", "--mem=4G", "--time=24:00:00", f"--chdir={REPO}",
    f"--output={output_dir}/slurm-%j.out",
    "--wrap", f"export RAYON_NUM_THREADS=4; exec {shlex.join(pull)}",
  ], text=True).strip()
  print(f"Submitted {job_id} starting at shard {len(shards)}", flush=True)
  return False


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output-dir", required=True, type=Path)
  parser.add_argument("--crawl", default=DEFAULT_CRAWL)
  parser.add_argument("--tokens", type=int, default=40_000_000_000)
  args = parser.parse_args()
  while True:
    try:
      if check(args.output_dir.resolve(), args.crawl, args.tokens):
        return
    except subprocess.CalledProcessError as error:
      print(f"Slurm command failed; will retry: {error}", flush=True)
    time.sleep(20 * 60)


if __name__ == "__main__":
  main()
