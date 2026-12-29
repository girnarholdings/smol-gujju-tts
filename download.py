"""Fast parallel HTTP Range downloader for Hugging Face parquet shards (avoids 64 MiB proxy cap)."""

import concurrent.futures
import http.client
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)

CHUNK = 16 * 1024 * 1024  # 16 MiB chunks


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def resolve_shard(idx):
    url = f"https://huggingface.co/datasets/SPRINGLab/IndicTTS_Gujarati/resolve/main/data/train-{idx:05d}-of-00029.parquet"
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        opener.open(urllib.request.Request(url, method="HEAD"), timeout=15)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 307, 308):
            loc = e.headers["Location"]
            size = int(e.headers["x-linked-size"])
            return loc, size
        raise
    raise RuntimeError("Expected 302 redirect from HF")


def fetch_chunk(cdn_url, start, end):
    expected = end - start + 1
    for attempt in range(5):
        try:
            req = urllib.request.Request(cdn_url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                buf = resp.read()
            if len(buf) != expected:
                raise IOError(f"Short read {len(buf)} != {expected}")
            return start, buf
        except Exception as e:
            if attempt == 4:
                raise
            time.sleep(1.0 * (attempt + 1))


def download_shard(idx):
    out = DATA / f"train-{idx:05d}.parquet"
    cdn_url, total = resolve_shard(idx)
    if out.exists() and out.stat().st_size == total:
        print(f"Shard {idx:05d} already complete ({total/1e6:.1f} MB)", flush=True)
        return out

    t0 = time.perf_counter()
    ranges = [(s, min(total - 1, s + CHUNK - 1)) for s in range(0, total, CHUNK)]
    with open(out, "wb") as f:
        f.truncate(total)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(fetch_chunk, cdn_url, s, e) for s, e in ranges]
            for fut in concurrent.futures.as_completed(futs):
                start, buf = fut.result()
                f.seek(start)
                f.write(buf)
    dt = time.perf_counter() - t0
    print(f"Downloaded shard {idx:05d}: {total/1e6:.1f} MB in {dt:.1f}s ({total/1e6/dt:.1f} MB/s)", flush=True)
    return out


if __name__ == "__main__":
    indices = [int(a) for a in sys.argv[1:]] or [7, 8, 6]
    for idx in indices:
        download_shard(idx)
