"""Download GDSC2 release 8.5 and CCLE genotype calls into data/raw/ (about 2.2 GB)."""

import json
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
GDSC = "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/"
FILES = [
    "screened_compounds_rel_8.5.csv",
    "Cell_Lines_Details.xlsx",
    "GDSC2_fitted_dose_response_27Oct23.csv",
    "GDSC2_public_raw_data_27Oct23.csv",
]
CBIO = "https://www.cbioportal.org/api/"
STUDY = "ccle_broad_2019"
GENES = {"BRAF": 673, "TP53": 7157, "ERBB2": 2064}


def fetch(name: str) -> None:
    out = RAW / name
    if out.exists():
        print("already present:", name)
        return
    print("downloading:", name)
    part = out.with_suffix(out.suffix + ".part")
    with urllib.request.urlopen(GDSC + name) as r, open(part, "wb") as f:
        size = int(r.headers["Content-Length"])
        shutil.copyfileobj(r, f, 1 << 20)
    if part.stat().st_size != size:
        raise OSError(f"{name}: incomplete download")
    part.rename(out)


def api(path: str, body: dict | None = None):
    req = urllib.request.Request(
        CBIO + path,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def fetch_genotypes() -> None:
    """One row per CCLE line. Missing profiling stays missing, it is not called wild type."""
    genes = list(GENES.values())
    seq = set(api(f"sample-lists/{STUDY}_sequenced/sample-ids"))
    cna_ids = set(api(f"sample-lists/{STUDY}_cna/sample-ids"))
    muts = api(
        f"molecular-profiles/{STUDY}_mutations/mutations/fetch?projection=DETAILED",
        {"sampleListId": f"{STUDY}_sequenced", "entrezGeneIds": genes},
    )
    cna = api(
        f"molecular-profiles/{STUDY}_cna/discrete-copy-number/fetch"
        "?discreteCopyNumberEventType=ALL",
        {"sampleListId": f"{STUDY}_cna", "entrezGeneIds": [GENES["ERBB2"]]},
    )
    braf = {m["sampleId"] for m in muts
            if m["entrezGeneId"] == 673 and str(m.get("proteinChange")).startswith("V600")}
    tp53 = {m["sampleId"] for m in muts if m["entrezGeneId"] == 7157}
    amp = {c["sampleId"] for c in cna if c["alteration"] == 2}
    ids = sorted(seq | cna_ids)
    t = pd.DataFrame({"ccle_id": ids})
    t["braf_v600"] = pd.array([i in braf if i in seq else None for i in ids], dtype="boolean")
    t["tp53_mut"] = pd.array([i in tp53 if i in seq else None for i in ids], dtype="boolean")
    t["erbb2_amp"] = pd.array([i in amp if i in cna_ids else None for i in ids], dtype="boolean")
    t.to_csv(RAW / "ccle_genotypes.csv", index=False)
    print(t.drop(columns="ccle_id").apply(lambda s: s.value_counts(dropna=False)).to_string())


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        fetch(f)
    fetch_genotypes()
