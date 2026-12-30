"""
Step 1 (Disease Classification):
Download open-access 3D T1w NIfTI MRI cohorts across 5 clinical categories:
  0: Healthy
  1: AD (Alzheimer's Disease)
  2: MCI (Mild Cognitive Impairment)
  3: PD (Parkinson's Disease)
  4: Tumor (Brain Tumor)

Outputs:
  - D:/NeuroAgeAI/disease_classification/raw/<source_dataset>/<filename>
  - D:/NeuroAgeAI/disease_classification/manifests/raw_manifest.csv
"""
import csv
import gzip
import io
import json
import os
import random
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def make_session():
    sess = requests.Session()
    retry = Retry(total=5, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET", "HEAD"])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess

SESSION = make_session()

ROOT = Path(r"D:\NeuroAgeAI\disease_classification")
RAW_DIR = ROOT / "raw"
MANIFEST_DIR = ROOT / "manifests"
RAW_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Healthy", "AD", "MCI", "PD", "Tumor"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

SEED = 42
rng = random.Random(SEED)


def s3_list_keys(prefix: str, suffix_filter=None, max_pages: int = 20) -> list[str]:
    keys = []
    token = None
    for _ in range(max_pages):
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        last_err = None
        for attempt in range(4):
            try:
                r = SESSION.get("https://s3.amazonaws.com/openneuro.org", params=params, timeout=30)
                r.raise_for_status()
                break
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        else:
            raise last_err
        root = ET.fromstring(r.text)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for c in root.findall("s3:Contents", ns):
            k = c.find("s3:Key", ns).text
            if suffix_filter is None or suffix_filter(k):
                keys.append(k)
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            token = root.find("s3:NextContinuationToken", ns).text
        else:
            break
    return keys


def build_candidate_records() -> list[dict]:
    records = []

    def add_rec(class_name, source_dataset, subject_uid, session_id, age, sex, raw_label, skull_stripped, url, rel_name):
        records.append({
            "sample_id": f"{source_dataset}__{subject_uid}__{session_id}".replace("/", "_"),
            "class_name": class_name,
            "class_idx": CLASS_TO_IDX[class_name],
            "source_dataset": source_dataset,
            "subject_uid": f"{source_dataset}_{subject_uid}",
            "session_id": str(session_id),
            "age": str(age) if age is not None else "",
            "sex": str(sex) if sex is not None else "",
            "raw_label": str(raw_label),
            "already_skull_stripped": int(bool(skull_stripped)),
            "url": url,
            "local_path": str(RAW_DIR / source_dataset / rel_name),
        })

    print("[1/6] Loading radiata-ai/brain-structure + OASIS-1 + OASIS-2 clinical tables...")
    rad_rows = list(csv.DictReader(io.StringIO(
        requests.get("https://huggingface.co/datasets/radiata-ai/brain-structure/resolve/main/metadata.csv", timeout=30).text
    )))
    o1_rows = list(csv.DictReader(io.StringIO(
        requests.get("https://huggingface.co/datasets/ProbioticFarmer/oasis-1-lab-processed/resolve/main/oasis_cross-sectional.csv", timeout=20).text
    )))
    o1_cdr = {}
    for x in o1_rows:
        parts = x["ID"].split("_")
        if len(parts) >= 2 and parts[0] == "OAS1":
            o1_cdr["OASIS1" + parts[1]] = x.get("CDR", "")

    o2_rows = list(csv.DictReader(io.StringIO(
        requests.get("https://raw.githubusercontent.com/infomindgithub/Machine-Learning-Engineer-Nanodegree-Capstone-PROJECT-ANALYSIS/master/oasis_longitudinal.csv", timeout=20).text
    )))
    o2_map = {}
    for x in o2_rows:
        sid = x["Subject ID"].replace("OAS2_", "OASIS2")
        mr_num = int(x["MRI ID"].split("_")[-1][2:])
        o2_map[(sid, f"{mr_num:02d}")] = x

    rad_hc_o1, rad_hc_o2, rad_hc_ixi, rad_hc_dlbs = [], [], [], []
    rad_base = "https://huggingface.co/datasets/radiata-ai/brain-structure/resolve/main/"
    for r in rad_rows:
        st = r["study"]
        pid = r["participant_id"]
        ses = r["session_id"]
        age_val = float(r["age"]) if r.get("age") else 0.0
        sex = r.get("sex", "")
        t1_rel = r["t1_local_path"]
        url = rad_base + t1_rel
        fname = f"{pid}_{ses}.nii.gz"

        if st == "OASIS-1":
            cdr = o1_cdr.get(pid, "")
            if cdr in ("1", "2"):
                add_rec("AD", "radiata_OASIS1", pid, ses, r["age"], sex, f"OASIS1_CDR={cdr}", True, url, fname)
            elif cdr == "0.5":
                add_rec("MCI", "radiata_OASIS1", pid, ses, r["age"], sex, "OASIS1_CDR=0.5", True, url, fname)
            elif r["clinical_diagnosis"] == "cognitively_normal" and age_val >= 50:
                rad_hc_o1.append((pid, ses, r["age"], sex, f"OASIS1_CDR={cdr or '0_young'}", url, fname))
        elif st == "OASIS-2":
            row2 = o2_map.get((pid, ses))
            if not row2:
                continue
            cdr = row2.get("CDR", "")
            grp = row2.get("Group", "")
            if cdr in ("1", "2"):
                add_rec("AD", "radiata_OASIS2", pid, ses, r["age"], sex, f"OASIS2_CDR={cdr}_{grp}", True, url, fname)
            elif cdr == "0.5" and r["clinical_diagnosis"] == "Alzheimers_disease":
                add_rec("MCI", "radiata_OASIS2", pid, ses, r["age"], sex, f"OASIS2_CDR=0.5_{grp}", True, url, fname)
            elif cdr == "0" and r["clinical_diagnosis"] == "cognitively_normal":
                rad_hc_o2.append((pid, ses, r["age"], sex, f"OASIS2_CDR=0_{grp}", url, fname))
        elif st == "IXI" and r["clinical_diagnosis"] == "cognitively_normal" and age_val >= 55:
            rad_hc_ixi.append((pid, ses, r["age"], sex, "IXI_normal", url, fname))
        elif st == "DLBS" and r["clinical_diagnosis"] == "cognitively_normal" and age_val >= 55:
            rad_hc_dlbs.append((pid, ses, r["age"], sex, "DLBS_normal", url, fname))

    # Sample ~125 age-matched Healthy controls from radiata-ai (avoid repeating same OASIS-2 AD/MCI converter IDs)
    oasis2_ad_mci_pids = {rec["subject_uid"].split("_", 1)[1] for rec in records if rec["source_dataset"] == "radiata_OASIS2"}
    rad_hc_o2_clean = [x for x in rad_hc_o2 if x[0] not in oasis2_ad_mci_pids]
    rng.shuffle(rad_hc_o1)
    rng.shuffle(rad_hc_o2_clean)
    rng.shuffle(rad_hc_ixi)
    rng.shuffle(rad_hc_dlbs)
    for src_tag, lst, cap in [
        ("radiata_OASIS1", rad_hc_o1, 50),
        ("radiata_OASIS2", rad_hc_o2_clean, 45),
        ("radiata_IXI", rad_hc_ixi, 15),
        ("radiata_DLBS", rad_hc_dlbs, 15),
    ]:
        for pid, ses, age, sex, rlbl, url, fname in lst[:cap]:
            add_rec("Healthy", src_tag, pid, ses, age, sex, rlbl, True, url, fname)

    print("[2/6] Collecting OpenNeuro ds001907 (PD + Healthy Aging skull-stripped T1wbrain)...")
    keys_1907 = s3_list_keys("ds001907/derivatives/", lambda k: k.endswith("_T1wbrain.nii.gz"))
    for k in sorted(keys_1907):
        parts = k.split("/")
        pid = parts[2]
        ses = parts[3]
        url = f"https://s3.amazonaws.com/openneuro.org/{k}"
        if pid.startswith("sub-RC42"):
            add_rec("PD", "openneuro_ds001907", pid, ses, "", "", "PD", True, url, f"{pid}_{ses}.nii.gz")
        elif pid.startswith("sub-RC41"):
            add_rec("Healthy", "openneuro_ds001907", pid, ses, "", "", "HealthyAging", True, url, f"{pid}_{ses}.nii.gz")

    print("[3/6] Collecting OpenNeuro ds004392, ds004471, ds005892 (PD + Healthy)...")
    # ds004392 (all PD)
    dx_rows = {r["participant_id"]: r["Dx"] for r in csv.DictReader(io.StringIO(
        requests.get("https://s3.amazonaws.com/openneuro.org/ds004392/phenotype/dx_deidentified.tsv", timeout=15).text
    ), delimiter="\t")}
    p_4392 = {r["participant_id"]: r for r in csv.DictReader(io.StringIO(
        requests.get("https://s3.amazonaws.com/openneuro.org/ds004392/participants.tsv", timeout=15).text
    ), delimiter="\t")}
    for k in sorted(s3_list_keys("ds004392/", lambda x: "/anat/" in x and x.endswith("_T1w.nii.gz"))):
        pid = k.split("/")[1]
        ses = k.split("/")[2]
        info = p_4392.get(pid, {})
        add_rec("PD", "openneuro_ds004392", pid, ses, info.get("age", ""), info.get("sex", ""),
                dx_rows.get(pid, "PD"), False, f"https://s3.amazonaws.com/openneuro.org/{k}", f"{pid}_{ses}.nii.gz")

    # ds004471 (all PD)
    p_4471 = {r["participant_id"]: r for r in csv.DictReader(io.StringIO(
        requests.get("https://s3.amazonaws.com/openneuro.org/ds004471/participants.tsv", timeout=15).text
    ), delimiter="\t")}
    for k in sorted(s3_list_keys("ds004471/", lambda x: "/anat/" in x and x.endswith("_T1w.nii.gz"))):
        pid = k.split("/")[1]
        info = p_4471.get(pid, {})
        add_rec("PD", "openneuro_ds004471", pid, "ses-01", info.get("age", ""), info.get("sex", ""),
                "PD_DBS", False, f"https://s3.amazonaws.com/openneuro.org/{k}", f"{pid}.nii.gz")

    # ds005892 (Control vs PD-NC vs PD-MCI)
    p_5892 = {r["participant_id"]: r for r in csv.DictReader(io.StringIO(
        requests.get("https://s3.amazonaws.com/openneuro.org/ds005892/participants.tsv", timeout=15).text
    ), delimiter="\t")}
    for k in sorted(s3_list_keys("ds005892/", lambda x: "/anat/" in x and x.endswith("_T1w.nii.gz"))):
        pid = k.split("/")[1]
        info = p_5892.get(pid, {})
        grp = info.get("group", "")
        cls = "Healthy" if grp == "Control" else "PD"
        add_rec(cls, "openneuro_ds005892", pid, "ses-01", info.get("age", ""), info.get("sex", ""),
                grp, False, f"https://s3.amazonaws.com/openneuro.org/{k}", f"{pid}.nii.gz")

    print("[4/6] Collecting OpenNeuro ds007561 (AD / MCI / Control) & ds007522 (Healthy >=55y)...")
    p_7561 = {r["participant_id"]: r for r in csv.DictReader(io.StringIO(
        requests.get("https://s3.amazonaws.com/openneuro.org/ds007561/participants.tsv", timeout=15).text
    ), delimiter="\t")}
    for k in sorted(s3_list_keys("ds007561/", lambda x: "/anat/" in x and x.endswith("_T1w.nii.gz"))):
        pid = k.split("/")[1]
        info = p_7561.get(pid, {})
        diag = info.get("diagnosis", "")
        cls = "Healthy" if diag == "Control" else ("AD" if diag == "AD" else "MCI")
        add_rec(cls, "openneuro_ds007561", pid, "ses-01", info.get("age", ""), info.get("gender", ""),
                diag, False, f"https://s3.amazonaws.com/openneuro.org/{k}", f"{pid}.nii.gz")

    p_7522 = list(csv.DictReader(io.StringIO(
        requests.get("https://s3.amazonaws.com/openneuro.org/ds007522/participants.tsv", timeout=20).text
    ), delimiter="\t"))
    older_7522 = [r for r in p_7522 if r.get("age", "").replace(".", "").isdigit() and float(r["age"]) >= 55]
    rng.shuffle(older_7522)
    picked_7522 = 0
    for row in older_7522:
        if picked_7522 >= 55:
            break
        pid = row["participant_id"]
        sub_keys = s3_list_keys(f"ds007522/{pid}/", lambda x: "/anat/" in x and x.endswith("_T1w.nii.gz"), max_pages=1)
        if not sub_keys:
            continue
        k = sorted(sub_keys)[0]
        add_rec("Healthy", "openneuro_ds007522", pid, "ses-01", row.get("age", ""), row.get("sex", ""),
                "PAN_HealthyAging", False, f"https://s3.amazonaws.com/openneuro.org/{k}", f"{pid}.nii.gz")
        picked_7522 += 1

    print("[5/6] Collecting OpenNeuro Tumor cohorts (ds004717, ds005003, ds007345)...")
    p_4717 = {r["participant_id"]: r for r in csv.DictReader(io.StringIO(
        requests.get("https://s3.amazonaws.com/openneuro.org/ds004717/participants.tsv", timeout=15).text
    ), delimiter="\t")}
    for k in sorted(s3_list_keys("ds004717/", lambda x: "/anat/" in x and x.endswith("_T1w.nii.gz"))):
        pid = k.split("/")[1]
        info = p_4717.get(pid, {})
        add_rec("Tumor", "openneuro_ds004717", pid, "ses-01", info.get("age", ""), info.get("gender", ""),
                info.get("tumor_type", "glioma"), False, f"https://s3.amazonaws.com/openneuro.org/{k}", f"{pid}.nii.gz")

    seen_5003 = set()
    for k in sorted(s3_list_keys("ds005003/", lambda x: "/anat/" in x and x.endswith("_T1w.nii.gz"))):
        pid = k.split("/")[1]
        if pid in seen_5003:
            continue
        seen_5003.add(pid)
        add_rec("Tumor", "openneuro_ds005003", pid, "ses-1", "", "", "BrainTumor", False,
                f"https://s3.amazonaws.com/openneuro.org/{k}", f"{pid}.nii.gz")

    p_7345 = {r["participant_id"]: r for r in csv.DictReader(io.StringIO(
        requests.get("https://s3.amazonaws.com/openneuro.org/ds007345/participants.tsv", timeout=15).text
    ), delimiter="\t")}
    seen_7345 = set()
    for k in sorted(s3_list_keys("ds007345/", lambda x: "/anat/" in x and x.endswith("_T1w.nii.gz"))):
        pid = k.split("/")[1]
        if pid in seen_7345:
            continue
        seen_7345.add(pid)
        info = p_7345.get(pid, {})
        add_rec("Tumor", "openneuro_ds007345", pid, "run-01", info.get("age", ""), info.get("sex", ""),
                f"meningioma_{info.get('morphology', '')}", False, f"https://s3.amazonaws.com/openneuro.org/{k}", f"{pid}.nii.gz")

    print("[6/6] Collecting BraTS2023 Glioma + Meningioma T1n NIfTIs...")
    for repo, tag, prefix_strip, cap in [
        ("MedOtter/brats2023-gli-dataset", "brats23_gli", "data/nii/BraTS2023_GLI/", 40),
        ("MedOtter/brats2023-men-dataset", "brats23_men", "data/nii/BraTS2023_MEN/", 40),
    ]:
        r_j = requests.get(f"https://huggingface.co/datasets/{repo}/resolve/main/train.jsonl", stream=True, timeout=30)
        items = []
        for line in r_j.iter_lines(decode_unicode=True):
            if line:
                items.append(json.loads(line))
        rng.shuffle(items)
        picked = 0
        for it in items:
            if picked >= cap:
                break
            pid = it["patient_id"]
            t1n = it["modalities"]["t1n"]
            sub_path = t1n.split(prefix_strip, 1)[-1]
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{sub_path}"
            add_rec("Tumor", tag, pid, "t1n", "", "", tag, True, url, f"{pid}.nii.gz")
            picked += 1

    return records


def download_one(rec: dict) -> tuple[str, bool, str]:
    dst = Path(rec["local_path"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 20000:
        try:
            with open(dst, "rb") as f:
                if f.read(2) == b"\x1f\x8b":
                    return rec["sample_id"], True, "cached"
        except Exception:
            pass
    for attempt in range(4):
        try:
            r = SESSION.get(rec["url"], timeout=120)
            if r.status_code == 200 and len(r.content) > 20000:
                tmp = dst.with_suffix(".tmp")
                with open(tmp, "wb") as f:
                    f.write(r.content)
                tmp.replace(dst)
                return rec["sample_id"], True, "downloaded"
        except Exception as e:
            if attempt == 3:
                return rec["sample_id"], False, str(e)
        time.sleep(1.5 * (attempt + 1))
    return rec["sample_id"], False, "failed_status"


def main():
    t0 = time.time()
    records = build_candidate_records()
    from collections import Counter
    print("\nPlanned sample counts by class:")
    for c in CLASSES:
        n_c = sum(1 for r in records if r["class_name"] == c)
        srcs = dict(Counter(r["source_dataset"] for r in records if r["class_name"] == c))
        print(f"  {c:8s}: {n_c:4d} scans | sources={srcs}")
    print(f"Total planned: {len(records)} scans")

    done_lock = threading.Lock()
    ok_ids = set()
    fail_list = []
    done_cnt = 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(download_one, r) for r in records]
        for fut in as_completed(futs):
            sid, ok, msg = fut.result()
            with done_lock:
                done_cnt += 1
                if ok:
                    ok_ids.add(sid)
                else:
                    fail_list.append((sid, msg))
                if done_cnt % 100 == 0 or done_cnt == len(records):
                    print(f"  Progress: {done_cnt}/{len(records)} (ok={len(ok_ids)}, fail={len(fail_list)}, elapsed={time.time()-t0:.1f}s)")

    kept = [r for r in records if r["sample_id"] in ok_ids]
    out_csv = MANIFEST_DIR / "raw_manifest.csv"
    if kept:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(kept[0].keys()))
            writer.writeheader()
            writer.writerows(kept)

    print(f"\nSaved manifest: {out_csv} ({len(kept)} rows), failures={len(fail_list)}")
    if fail_list:
        print("Sample failures:", fail_list[:10])


if __name__ == "__main__":
    main()
