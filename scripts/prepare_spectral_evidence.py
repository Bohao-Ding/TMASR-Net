"""Stage licensed optical confirmation intervals and independent spike-timed recordings."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile

import requests

from prepare_transient_holdout import DATA as PREFIX_DATA, FLY_STOP, HOLDOUT, RECORDS, stage_intervals

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "paper_data" / "spectral_evidence_20261127"
OUTPUT = ROOT / "artifacts" / "spectral_evidence_20261127"
FROZEN = ROOT / "configs" / "calcium_imaging"
START, STOP = 4800, 5600
FLY = (6296555, "1_Fly_GCaMP7f_442x442x14951_{role}SNR.tif")
OPTICAL_TEST = {"zebrafish_01":(6500,6900), "fly_01":(6500,6900),
                "mouse_04":(1850,2250), "mouse_05":(1850,2250)}


def download(asset):
    path = DATA / "dandi" / Path(asset["path"]).name
    part = path.with_suffix(".partial")
    size = asset["bytes"]
    if path.exists() and path.stat().st_size == size:
        return
    with requests.Session() as client:
        offset = part.stat().st_size if part.exists() else 0
        failures = 0
        while offset < size:
            end = min(offset + (8 if failures else 32) * 1024**2, size) - 1
            try:
                with client.get(asset["source"], params={"range_start":offset,"range_end":end,"retry":failures},
                                headers={"Range":f"bytes={offset}-{end}","Accept-Encoding":"identity"},
                                stream=True, timeout=(15,45)) as response:
                    response.raise_for_status()
                    if response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                        raise OSError("Unexpected NWB byte range")
                    with part.open("ab") as stream:
                        for chunk in response.iter_content(1024**2):
                            stream.write(chunk)
                if part.stat().st_size != end + 1:
                    raise OSError("Incomplete NWB block")
                failures = 0
            except (requests.RequestException, OSError) as error:
                failures += 1
                print(path.name, offset, str(error)[:160], flush=True)
                if failures >= 7:
                    raise
                time.sleep(min(10, failures*2))
            offset = part.stat().st_size if part.exists() else 0
    part.replace(path)
    print(path.name, size, "bytes ready", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    splits={"paired":(START,STOP,"paired"), "windows":(5650,6450,"window_comparison"),
            "readout":(2350,3150,"readout"), "long_control":(4125,4775,"long_control")}
    manifests = {"dandi":"dandi_assets.json", "dandi_transfer":"dandi_transfer_assets.json",
                 "dandi_audit":"dandi_audit_assets.json"}
    parser.add_argument("group", choices=("prefix", *splits, "causal_optical", *manifests))
    group = parser.parse_args().group
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if group == "prefix":
        stage_intervals(RECORDS, 0, 1800, PREFIX_DATA)
        stage_intervals({"fly_01": FLY}, 0, FLY_STOP, HOLDOUT)
        return
    if group == "causal_optical":
        records = {**RECORDS, "fly_01": FLY}
        for first,last in dict.fromkeys(OPTICAL_TEST.values()):
            stage_intervals({r:records[r] for r,times in OPTICAL_TEST.items() if times==(first,last)},
                            first,last,DATA/"causal_optical")
        return
    if group in splits:
        first,last,folder=splits[group]
        stage_intervals({**RECORDS, "fly_01": FLY}, first, last, DATA / folder)
        return
    (DATA / "dandi").mkdir(parents=True, exist_ok=True)
    path = OUTPUT / manifests[group]
    copyfile(FROZEN / path.name, path)
    seal = {"dandi_transfer": "confirmation_freeze.json", "dandi_audit": "audit_freeze.json"}.get(group)
    if seal:
        target = OUTPUT / "causal_time" / seal
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(FROZEN / seal, target)
    assets = json.loads(path.read_text(encoding="utf-8"))["assets"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, assets))


if __name__ == "__main__":
    main()
