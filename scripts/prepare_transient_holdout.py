"""Stage fixed later intervals from the licensed DeepCAD-RT TIFF archives."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import struct
import time

import numpy as np
import requests
import tifffile

DATA = Path(__file__).resolve().parents[1] / "paper_data" / "cuda_supplement_20261127"
HOLDOUT = DATA / "transient_holdout"
START, STOP = 3300, 4100
RECORDS = {
    "zebrafish_01": (6339707, "01_ZebrafishOT_GCaMP6s_492x492x6955_{role}SNR.tif"),
    "mouse_04": (6321543, "04_MouseNeurons_GCaMP6f_90umdepth_50mWpower_30Hz_{role}SNR_MCRound1.tif"),
    "mouse_05": (6321543, "05_MouseNeurons_GCaMP6f_100umdepth_50mWpower_30Hz_{role}SNR_MCRound1.tif"),
}
ROLES = ("low", "high")
CHUNK = 32 * 1024**2
FLY_STOP = 2300


def layout(path):
    with tifffile.TiffFile(path) as original:
        first, second = original.pages[0], original.pages[1]
        start = first.dataoffsets[0]
        return (start, second.dataoffsets[0] - start, first.offset - start,
                original.byteorder, original.is_bigtiff, first.shape, first.dtype)


def fetch(job, destination=HOLDOUT):
    name, url, start, stop = job
    path = destination / f"{name}.{start}.part"
    progress = path.stat().st_size if path.exists() else 0
    attempts = 0
    while progress < stop - start:
        try:
            offset = start + progress
            end = min(stop, offset + 8 * 1024**2) if attempts else stop
            with requests.get(url, params={"download": 1, "start": offset, "retry": attempts},
                              headers={"Range": f"bytes={offset}-{end-1}", "Accept-Encoding": "identity"},
                              stream=True, timeout=(15, 27)) as response:
                response.raise_for_status()
                expected = f"bytes {offset}-{end-1}/"
                if not response.headers.get("Content-Range", "").startswith(expected):
                    raise OSError(f"Unexpected Content-Range: {response.headers.get('Content-Range')}")
                with path.open("ab") as file:
                    for data in response.iter_content(1024**2):
                        file.write(data)
        except (OSError, requests.RequestException) as error:
            attempts += 1
            print(name, start, type(error).__name__, attempts, flush=True)
            if attempts >= 8:
                raise
            time.sleep(min(15, 2 * attempts))
        progress = path.stat().st_size if path.exists() else 0
    if progress != stop - start:
        raise OSError(f"Wrong range length: {path}")
    return path


def decode(name, files, meta, first=START, last=STOP, destination=HOLDOUT):
    base, stride, ifd, byteorder, big, (height, width), dtype = meta
    target = destination / f"{name}.npy"
    buffer = destination / f"{name}.bytes"
    with buffer.open("wb") as out:
        for path in files:
            with path.open("rb") as item:
                while chunk := item.read(8 * 1024**2):
                    out.write(chunk)
    data = np.memmap(buffer, dtype="uint8", mode="r")
    count_format = f"{byteorder}{'Q' if big else 'H'}"
    offset_format = f"{byteorder}{'Q' if big else 'I'}"
    count_size, entry_size = (8, 20) if big else (2, 12)
    for index in range(last - first):
        current = index * stride + ifd
        entries, = struct.unpack_from(count_format, data, current)
        next_ifd, = struct.unpack_from(offset_format, data, current + count_size + entry_size * entries)
        if next_ifd != base + (first + index + 1) * stride + ifd:
            raise ValueError(f"Unexpected TIFF directory chain at {name}, frame {first + index}")
    frames = np.ndarray((last - first, height, width), dtype=dtype.newbyteorder(byteorder), buffer=data,
                        strides=(stride, width * 2, 2))
    partial = target.with_suffix(".tmp")
    staged = np.lib.format.open_memmap(partial, mode="w+", dtype=dtype, shape=frames.shape)
    np.copyto(staged, frames)
    del staged, frames, data
    partial.replace(target)
    print(f"prepared {name}, source frames [{first},{last})", flush=True)


def stage_intervals(specification, first, last, destination=HOLDOUT):
    destination.mkdir(parents=True, exist_ok=True)
    pending = {}
    for record, (identifier, fmt) in specification.items():
        for role in ROLES:
            name = f"{record}_{role}"
            if (destination / f"{name}.npy").exists():
                continue
            url = f"https://zenodo.org/records/{identifier}/files/{fmt.format(role=role)}"
            prefix = DATA / f"{name}.prefix.tif"
            if first == 0 or not prefix.exists():
                prefix = fetch((name, url, 0, 2 * 1024**2), destination)
            meta = layout(prefix)
            base, stride = meta[:2]
            lo, hi = base + first * stride, base + last * stride
            pending[name] = (meta, [(name, url, pos, min(pos + CHUNK, hi)) for pos in range(lo, hi, CHUNK)])
    with ThreadPoolExecutor(max_workers=10) as pool:
        submitted = {name: (meta, [pool.submit(fetch, job, destination) for job in jobs])
                     for name, (meta, jobs) in pending.items()}
        for name, (meta, futures) in submitted.items():
            decode(name, [future.result() for future in futures], meta, first, last, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fly", action="store_true")
    args = parser.parse_args()
    if args.fly:
        stage_intervals({"fly_01": (6296555, "1_Fly_GCaMP7f_442x442x14951_{role}SNR.tif")}, 0, FLY_STOP)
    else:
        stage_intervals(RECORDS, START, STOP)


if __name__ == "__main__":
    main()
