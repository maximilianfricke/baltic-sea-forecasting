"""Mirror public Google Drive files and folders into a local directory.

Stdlib only, so it runs with the cluster's system python3. Downloads one file
at a time, skips files that already exist (resumable), writes to ``.part``
files first, backs off when Drive throttles and caps the download rate.

Usage:
    python3 drive_mirror.py [--time-chunks N | --time-range FIRST LAST] DEST_ROOT ITEM [ITEM ...]

where each ITEM is ``kind:drive_id:relative/path`` with kind ``file`` or
``folder``. A folder is mirrored recursively into DEST_ROOT/relative/path.

With ``--time-chunks N``, only the first N time chunks of the zarr arrays
``state`` and ``forcing`` are downloaded; with ``--time-range FIRST LAST``,
only time indices FIRST to LAST (inclusive). These mdp datastores are stored
as [feature, time, grid_index] with one time step per chunk, so chunk
``0.<t>.0`` holds time index t. All other files are downloaded in full.

The Njord 0.25-degree analysis stores are daily from 2023-01-01 (index 0) to
2024-12-31 (index 730).
"""

# Standard library
import os
import re
import sys
import time
import urllib.error
import urllib.request

MAX_BYTES_PER_SECOND = 40e6
CHUNK = 1 << 20
LISTING_URL = "https://drive.google.com/embeddedfolderview?id={}"
DOWNLOAD_URL = (
    "https://drive.usercontent.google.com/download?id={}"
    "&export=download&confirm=t"
)
TIME_CHUNKED_ARRAYS = ("state", "forcing")
CHUNK_NAME = re.compile(r"^\d+\.(\d+)\.\d+$")
ENTRY_PATTERN = re.compile(
    r'href="https://drive\.google\.com/(drive/folders|file/d)/'
    r'([A-Za-z0-9_-]+)[^"]*".*?flip-entry-title">([^<]*)',
    re.S,
)


def fetch(url, attempts=8):
    """Open a URL, backing off on throttling and transient errors."""
    delay = 10
    for attempt in range(1, attempts + 1):
        try:
            return urllib.request.urlopen(url, timeout=120)
        except (urllib.error.URLError, TimeoutError) as error:
            code = getattr(error, "code", None)
            if code == 404 or attempt == attempts:
                raise
            print(f"  retry {attempt} after {error} (wait {delay}s)", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 600)
    raise RuntimeError("unreachable")


def list_folder(folder_id):
    """Return [(is_folder, drive_id, name)] for a public Drive folder."""
    with fetch(LISTING_URL.format(folder_id)) as response:
        html = response.read().decode("utf-8", "replace")
    return [
        (kind.startswith("drive"), item_id, name)
        for kind, item_id, name in ENTRY_PATTERN.findall(html)
    ]


def download_file(file_id, path, stats):
    """Download one file unless it already exists."""
    if os.path.exists(path):
        stats["skipped"] += 1
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    started = time.monotonic()
    written = 0
    with fetch(DOWNLOAD_URL.format(file_id)) as response:
        content_type = response.headers.get("Content-Type", "")
        if content_type.startswith("text/html"):
            raise RuntimeError(f"Drive returned an HTML page for {path}")
        with open(part, "wb") as output:
            while True:
                block = response.read(CHUNK)
                if not block:
                    break
                output.write(block)
                written += len(block)
                # Sleep just enough to stay under the rate cap.
                ahead = written / MAX_BYTES_PER_SECOND - (
                    time.monotonic() - started
                )
                if ahead > 0:
                    time.sleep(ahead)
    os.replace(part, path)
    stats["files"] += 1
    stats["bytes"] += written


def wanted(path, name, time_chunks):
    """Skip time chunks outside the requested (first, last) range in
    state/forcing arrays."""
    if time_chunks is None:
        return True
    if os.path.basename(path) not in TIME_CHUNKED_ARRAYS:
        return True
    match = CHUNK_NAME.match(name)
    first, last = time_chunks
    return match is None or first <= int(match.group(1)) <= last


def mirror_folder(folder_id, path, stats, time_chunks=None):
    """Recursively mirror a Drive folder."""
    for is_folder, item_id, name in list_folder(folder_id):
        target = os.path.join(path, name)
        if is_folder:
            mirror_folder(item_id, target, stats, time_chunks)
        elif not wanted(path, name, time_chunks):
            stats["filtered"] += 1
        else:
            download_file(item_id, target, stats)
            if stats["files"] and stats["files"] % 50 == 0:
                report(stats)


def report(stats):
    elapsed = time.monotonic() - stats["started"]
    print(
        f"  {stats['files']} files, {stats['bytes'] / 1e9:.2f} GB downloaded, "
        f"{stats['skipped']} already present, "
        f"{stats['filtered']} time chunks not requested, {elapsed / 60:.1f} min",
        flush=True,
    )


def main(argv):
    time_chunks = None
    if len(argv) > 2 and argv[1] == "--time-chunks":
        time_chunks = (0, int(argv[2]) - 1)
        argv = argv[:1] + argv[3:]
    elif len(argv) > 3 and argv[1] == "--time-range":
        time_chunks = (int(argv[2]), int(argv[3]))
        argv = argv[:1] + argv[4:]
    if len(argv) < 3:
        print(__doc__)
        return 2
    root = argv[1]
    stats = {
        "files": 0,
        "bytes": 0,
        "skipped": 0,
        "filtered": 0,
        "started": time.monotonic(),
    }
    for item in argv[2:]:
        kind, item_id, relative = item.split(":", 2)
        target = os.path.join(root, relative)
        print(f"{kind} {relative}", flush=True)
        if kind == "folder":
            mirror_folder(item_id, target, stats, time_chunks)
        else:
            download_file(item_id, target, stats)
    report(stats)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
