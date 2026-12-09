#!/usr/bin/env python3
"""List the Liss export exams without a Grade Group (de-identified label extract only; study codes only).

status  'not in sheet'           study code absent from the patient sheet
        'in sheet, no GG'        row present (PI-RADS filled) but Grade Group empty
plus the one exam that has a GG but no research-scan date in the sheet (cannot be date-matched to the export).
Also notes whether the export holds expert lesion outlines (manual_contours/) for the exam.

  .venv/bin/python scripts/liss_meeting_missing_gg.py --out results/liss_meeting
"""
import argparse
import csv
import glob
import os

ROOT = "/data/liss_deid/imagined_export"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="/data/liss_work/labels_deid.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sheet = {r["pds"]: r for r in csv.DictReader(open(a.labels))}
    exams = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "PDS*")))
    rows = []
    for e in exams:
        r = sheet.get(e)
        expert = bool(glob.glob(os.path.join(ROOT, e, "*", "*", "manual_contours")))
        if r is None:
            st, pir = "not in sheet", ""
        elif r["gg"] == "":
            st, pir = "in sheet, no GG", r["pirads"].replace(".0", "")
        elif r["date_match"] != "True":
            st, pir = "has GG but no research-scan date in sheet", r["pirads"].replace(".0", "")
        else:
            continue
        rows.append({"study_code": e, "status": st, "sheet_grade_group": (r or {}).get("gg", "").replace(".0", ""),
                     "sheet_pirads": pir, "expert_lesion_outlines_in_export": "yes" if expert else "no"})
    with open(os.path.join(a.out, "missing_grade_groups.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n1 = sum(r["status"] == "not in sheet" for r in rows)
    n2 = sum(r["status"] == "in sheet, no GG" for r in rows)
    md = ["# Liss export: exams without a usable Grade Group", "",
          f"{len(exams)} exams in the export; {len(exams) - n1} appear in the patient sheet; "
          f"{len(exams) - n1 - n2} have a Grade Group.", "",
          f"- {n1} study codes are **missing from the sheet entirely**",
          f"- {n2} are **in the sheet but have no Grade Group** (PI-RADS filled)",
          "- 1 has a Grade Group but **no research-scan date** (lower section of the sheet), so the sheet row could "
          "not be confirmed against the export exam; it is used in the AUROC with that caveat", "",
          "| study code | status | sheet GG | sheet PI-RADS | expert lesion outlines in export |",
          "|---|---|---|---|---|"]
    md += [f"| {r['study_code']} | {r['status']} | {r['sheet_grade_group'] or '–'} | {r['sheet_pirads'] or '–'} | "
           f"{r['expert_lesion_outlines_in_export']} |" for r in rows]
    open(os.path.join(a.out, "missing_grade_groups.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
