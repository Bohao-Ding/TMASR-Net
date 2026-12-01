"""Verify partition and cohort provenance from local experiment receipts."""
from pathlib import Path

from prepare_spectral_evidence import DATA, OPTICAL_TEST, OUTPUT
from run_spectral_paired import read_json
from cuda_supplement_common import write_json


def audit():
    causal = OUTPUT/"causal_time"
    reference = OUTPUT/"causal_reference"
    cohort_names = {
        "development":"dandi_assets.json",
        "confirmation":"dandi_transfer_assets.json",
        "audit":"dandi_audit_assets.json",
    }
    subjects = set()
    counts = {}
    for group,name in cohort_names.items():
        manifest = read_json(OUTPUT/name)
        assets = manifest["assets"]
        expected = {a["subject"]:a["asset_id"] for a in assets}
        assert not (subjects & expected.keys())
        assert "spdx:CC-BY-4.0" in manifest["license"]
        assert all((DATA/"dandi"/Path(a["path"]).name).stat().st_size==a["bytes"] for a in assets)
        subjects.update(expected)
        folders = sorted((causal/group).glob("*/protocol.json"))
        actual = {}
        for f in folders:
            p = read_json(f)
            train,val,cal,test = (p[k] for k in ("train","validation","calibration","test"))
            assert train[0]<train[1]<=val[0]<val[1]<=cal[0]<cal[1]<=test[0]<test[1]
            assert test[0]<p["test_centres"][0]<p["test_centres"][1]<test[1]
            lags = p["timestamp_receipt"]
            assert lags["Past12"]["lag_ms_max"]<0 and lags["Sym12"]["lag_ms_max"]<=250
            assert all(v["lag_ms_min"]<=min(v["offset_ms_medians"])<=max(v["offset_ms_medians"])<=v["lag_ms_max"]
                       for v in lags.values())
            actual[f.parent.name] = p["asset_id"]
        assert actual==expected
        counts[group] = {"animals":len(folders),"separate_partitions":len(folders)}
    for path,seal in (("confirmation","confirmation_freeze.json"),("audit","audit_freeze.json")):
        assert read_json(causal/seal)["assets"]==[a["asset_id"] for a in read_json(OUTPUT/cohort_names[path])["assets"]]
    for f in sorted((reference/"optical").glob("*/protocol.json")):
        p = read_json(f)
        start,stop = OPTICAL_TEST[f.parent.name]
        assert p["train"][1]<=p["validation"][0]<p["validation"][1]<=start
        assert p["test"]==[start,stop] and p["centres"]==[start+7,stop-7]
    fixed = read_json(reference/"simulation/protocol.json")
    roles = [set(fixed[k]) for k in ("train","validation","test")]
    assert sum(map(len,roles))==len(set.union(*roles))
    write_json(OUTPUT/"independence_receipt.json",{"animal_cohorts":counts,"unique_subjects":len(subjects),
               "optical_test_ranges":OPTICAL_TEST,"simulation_seed_ranges":dict(zip(("train","validation","test"),
                                                                                   map(sorted,roles)))})
    print(counts,len(subjects),"distinct subjects")


if __name__=="__main__":
    audit()
