"""Convert Common Crawl WET files to local Parquet shards, one source at a time."""

import argparse
import gzip
from itertools import islice
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import pyarrow as pa
from pyarrow import parquet
from tokenizers import Tokenizer

from clubfm.data.sources.common_crawl import BASE_URL, DEFAULT_CRAWL, _wet_payloads
from clubfm.data.tokenization.cosmo2 import COSMO2_TOKENIZER_ID
from clubfm.data.transforms.packing import _document_groups


def retry(operation):
  for attempt in range(6):
    try:
      return operation()
    except (URLError, TimeoutError, ConnectionError, EOFError) as error:
      if isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}:
        raise
      if attempt == 5:
        raise
      delay = 5 * 2 ** attempt
      print(f"{error}. Retrying in {delay}s", flush=True)
      sleep(delay)


def convert(source, output, tokenizer, tokenizer_label):
  temporary = output.with_suffix(".parquet.part")
  schema = pa.schema([("text", pa.string())])
  tokens = 0
  with (
    urlopen(BASE_URL + source, timeout=60) as response,
    gzip.GzipFile(fileobj=response) as wet,
    parquet.ParquetWriter(temporary, schema, compression="zstd") as writer,
  ):
    documents = (
      text for payload in _wet_payloads(wet)
      if (text := payload.decode("utf-8", errors="replace")).strip()
    )
    for group in _document_groups(documents):
      encodings = tokenizer.encode_batch(group, add_special_tokens=False)
      tokens += sum(len(encoding.ids) + 1 for encoding in encodings)
      writer.write_table(pa.Table.from_arrays([pa.array(group)], schema=schema))
    writer.add_key_value_metadata({
      "wet_path": source,
      "tokenizer": tokenizer_label,
      "tokens_with_eos": str(tokens),
    })
  temporary.replace(output)
  return tokens


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--crawl", default=DEFAULT_CRAWL)
  parser.add_argument("--tokens", type=int, default=40_000_000_000)
  parser.add_argument("--tokenizer", default=COSMO2_TOKENIZER_ID)
  parser.add_argument("--tokenizer-revision", default="main")
  parser.add_argument("--start-index", type=int, default=0)
  parser.add_argument("--max-shards", type=int)
  args = parser.parse_args()
  if args.tokens <= 0 or args.start_index < 0 or (
    args.max_shards is not None and args.max_shards <= 0
  ):
    parser.error("Specify a positive token and shard budget and a nonnegative start index")

  destination = args.output_dir / args.crawl
  destination.mkdir(parents=True, exist_ok=True)
  label = f"{args.tokenizer}@{args.tokenizer_revision}"
  tokenizer = Tokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)
  total = 0
  manifest = f"{BASE_URL}crawl-data/{args.crawl}/wet.paths.gz"
  with retry(lambda: urlopen(manifest, timeout=60)) as response, gzip.GzipFile(
    fileobj=response
  ) as paths:
    indexed_paths = enumerate(paths)
    for index, raw_path in islice(indexed_paths, args.start_index, None):
      if args.max_shards is not None and index >= args.start_index + args.max_shards:
        print(f"Shard limit reached at {total:,} tokens. Next index: {index}", flush=True)
        return
      source = raw_path.decode("ascii").strip()
      output = destination / f"{index:06d}.parquet"
      if output.exists():
        metadata = parquet.read_metadata(output).metadata
        if (metadata.get(b"wet_path"), metadata.get(b"tokenizer")) != (
          source.encode(), label.encode()
        ):
          raise ValueError(f"Source or tokenizer mismatch in {output}")
        tokens = int(metadata[b"tokens_with_eos"])
      else:
        print(f"Converting {source} to {output}", flush=True)
        tokens = retry(lambda: convert(source, output, tokenizer, label))
      total += tokens
      print(f"{output}: {tokens:,} tokens, {total:,} total, next index {index + 1}", flush=True)
      if total >= args.tokens:
        return
  raise SystemExit(f"Crawl exhausted at {total:,} tokens")


if __name__ == "__main__":
  main()
