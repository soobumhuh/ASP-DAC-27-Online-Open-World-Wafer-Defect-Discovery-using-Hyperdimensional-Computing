#!/usr/bin/env python3
"""De-identified copy of the UCSD (Liss) RSI export. The original tree is only read, never changed.

Per exam (PDS id kept as the subject code):
  .mat volumes          hard-linked unchanged (pixel data only; checked: no text fields) except dcminfo.mat,
                        a dump of the DICOM header (names, IDs, birth date, accession, physicians) -> dropped
  text files            protocol_compliance_report.txt (operator, station) and predict_from_raw_data_args.json
                        (local paths) -> dropped; nnU-Net plans.json / dataset.json kept
  DICOM_Output          RSI_Visual_Report dropped (rendered report pages, may have burned-in text); other DICOMs
                        rewritten: private tags removed; patient / physician / operator / institution / device /
                        accession / free-text comment tags removed; PatientName = PatientID = PDS id; every date
                        shifted by one per-patient offset (-365..-30 days, intervals kept), times kept; all
                        instance / series / study / frame-of-reference UIDs (incl. references inside sequences and
                        file meta) remapped consistently to 2.25.<keyed hash>; PatientIdentityRemoved = YES
  manual_contours       expert RT structures (DICOM, processed as above; files named by original UID get the
                        remapped UID, dates in folder names shifted) and ctx_contours.mat (masks + ROI names)
  exam date folder      renamed to the shifted date
The secret (date offsets + UID key) goes to --key, outside the copy; without it the copy cannot be linked back.

  .venv/bin/python scripts/deid_liss.py --src /data/liss/imagined_export --dst /data/liss_deid/imagined_export \
      --key /data/liss_work/deid_key.json
"""
import argparse
import datetime as dt
import glob
import hashlib
import hmac
import json
import os
import re
import secrets

import pydicom
from pydicom.uid import UID

DROP_FILES = {"dcminfo.mat", "protocol_compliance_report.txt", "predict_from_raw_data_args.json"}
DROP_SERIES = {"RSI_Visual_Report"}
REMOVE = ["PatientBirthDate", "PatientBirthTime", "PatientComments", "StudyComments", "ImageComments",
          "OperatorsName", "ReferringPhysicianName", "PhysiciansOfRecord", "RequestingPhysician",
          "PerformingPhysicianName", "NameOfPhysiciansReadingStudy", "InstitutionAddress",
          "InstitutionalDepartmentName", "InstitutionName", "StationName", "DeviceSerialNumber", "PerformedLocation",
          "PerformedStationName", "PerformedStationAETitle", "AccessionNumber", "OtherPatientIDs",
          "OtherPatientIDsSequence", "OtherPatientNames", "PatientAddress", "PatientTelephoneNumbers",
          "PatientMotherBirthName", "MilitaryRank", "RequestAttributesSequence", "ReferencedPatientSequence",
          "ReferencedStudySequence", "AdmissionID", "IssuerOfPatientID", "PerformedProcedureStepID",
          "RequestedProcedureID", "ScheduledProcedureStepID", "CommentsOnThePerformedProcedureStep",
          "SourceApplicationEntityTitle", "DeidentificationMethodCodeSequence", "ReviewerName",
          "ContentCreatorName", "StructureSetName", "StructureSetDescription"]
KEEP_UI = {"SOPClassUID", "ReferencedSOPClassUID", "MediaStorageSOPClassUID", "TransferSyntaxUID",
           "ImplementationClassUID", "CodingSchemeUID", "ContextUID", "MappingResourceUID",
           "RelatedGeneralSOPClassUID", "ReferencedSOPClassUIDInFile"}
NO_SHIFT_IN = ("CodingScheme", "ContextGroup", "MappingResource", "Coding")


def uid_map(key, u):
    return UID("2.25." + str(int(hmac.new(key, str(u).encode(), hashlib.sha256).hexdigest()[:30], 16)))


def shift_da(v, days):
    d = dt.datetime.strptime(v[:8], "%Y%m%d") + dt.timedelta(days=days)
    return d.strftime("%Y%m%d") + v[8:]


def clean_path(rel, key, days):
    """Shift YYYY-MM-DD dates inside folder names (manual_contours/<pid>_rescanN_MR_<date>_<time>_...)."""
    f = lambda m: dt.datetime.strftime(dt.datetime.strptime(m.group(0), "%Y-%m-%d") + dt.timedelta(days=days),
                                       "%Y-%m-%d")
    rel = re.sub(r"_rescan\d+", "", rel)  # scanner-side research scan counter (= original PatientID)
    return re.sub(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", f, rel)


def shift_text(v, days):
    """Dates written into free text (e.g. StructureSetLabel '..._YYYYMMDD'): shifted like the DA elements."""
    def f(m):
        try:
            return shift_da(m.group(0), days)
        except ValueError:
            return m.group(0)
    return re.sub(r"(?<!\d)(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)", f, v)


def clean_name(fn, key):
    """DICOM files named by their original SOP instance UID get the remapped UID as name."""
    stem = fn[:-4]
    return (str(uid_map(key, stem)) + ".dcm") if re.fullmatch(r"[0-9.]+", stem) and stem.count(".") > 3 else fn


def clean(ds, key, days, pid, in_coding=False):
    ds.remove_private_tags()
    for kw in REMOVE:
        if kw in ds:
            delattr(ds, kw)
    for e in list(ds):
        kw = e.keyword or ""
        if e.VR == "SQ":
            for it in e.value:
                clean(it, key, days, pid, in_coding or any(s in kw for s in NO_SHIFT_IN))
        elif e.VR == "UI" and e.value and kw not in KEEP_UI:
            e.value = [uid_map(key, u) for u in e.value] if e.VM > 1 else uid_map(key, e.value)
        elif e.VR in ("DA", "DT") and e.value and not in_coding:
            e.value = [shift_da(str(x), days) for x in e.value] if e.VM > 1 else shift_da(str(e.value), days)
        elif e.VR == "PN" and e.value and kw != "PatientName":
            e.value = ""
        elif e.VR in ("LO", "SH", "ST", "LT", "UT") and isinstance(e.value, str) and e.value:
            e.value = shift_text(e.value, days)
    return ds


def dicom(src, dst, key, days, pid):
    ds = pydicom.dcmread(src)
    clean(ds, key, days, pid)
    ds.PatientName = pid
    ds.PatientID = pid
    ds.StudyID = "1"
    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "Liss export de-id: private tags and identifiers removed, dates shifted, UIDs remapped"
    if hasattr(ds, "file_meta"):
        for k in ("MediaStorageSOPInstanceUID",):
            if k in ds.file_meta:
                ds.file_meta[k].value = uid_map(key, ds.file_meta[k].value)
        ds.file_meta.ImplementationVersionName = "LISS_DEID"
        if "SourceApplicationEntityTitle" in ds.file_meta:
            del ds.file_meta.SourceApplicationEntityTitle
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    ds.save_as(dst, enforce_file_format=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--key", required=True)
    a = ap.parse_args()
    if os.path.exists(a.key):
        K = json.load(open(a.key))
    else:
        K = {"uid_key": secrets.token_hex(32), "date_offset_days": {}}
    key = bytes.fromhex(K["uid_key"])
    for pdir in sorted(glob.glob(os.path.join(a.src, "PDS*"))):
        pid = os.path.basename(pdir)
        days = K["date_offset_days"].setdefault(pid, -secrets.SystemRandom().randint(30, 365))
        for edir in sorted(glob.glob(os.path.join(pdir, "*"))):
            ed = os.path.basename(edir)
            new_ed = shift_da(ed[:8], days) + ed[8:]
            n_d = n_m = 0
            for root, dirs, files in os.walk(edir):
                rel = os.path.relpath(root, edir)
                if any(p in DROP_SERIES for p in rel.split(os.sep)):
                    continue
                for f in files:
                    if f in DROP_FILES:
                        continue
                    s = os.path.join(root, f)
                    nf = clean_name(f, key) if f.lower().endswith(".dcm") else f
                    d = os.path.join(a.dst, pid, new_ed, clean_path(rel, key, days), nf)
                    os.makedirs(os.path.dirname(d), exist_ok=True)
                    if f.lower().endswith(".dcm"):
                        dicom(s, d, key, days, pid)
                        n_d += 1
                    else:
                        if not os.path.exists(d):
                            os.link(s, d)
                        n_m += 1
            print(pid, new_ed, n_d, "dicom", n_m, "other", flush=True)
    os.umask(0o077)
    with open(a.key, "w") as f:
        json.dump(K, f, indent=1)
    os.chmod(a.key, 0o600)


if __name__ == "__main__":
    main()
