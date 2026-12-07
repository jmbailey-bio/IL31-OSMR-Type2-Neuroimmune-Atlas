#!/usr/bin/env python3
"""Labels from DailyMed and FAERS counts from FDA quarterly ASCII extracts.

api.fda.gov returned HTTP 429 with a Retry-After past the next UTC midnight, so
these tables are not OpenFDA JSON responses. They are the public DailyMed SPL
files and the public FAERS ASCII quarters 2024Q3 through 2026Q3. 2026Q4 was
not posted. The latest FDA receipt date in the files is reported explicitly.
OpenFDA JSON fetch policy (HTTP 404 NOT_FOUND/'No matches found' -> 0; raise
RuntimeError on other errors) lives in scripts/02_openfda_faers_ddi_and_labels.py.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

import importlib.util

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "faers"
RESULTS = ROOT / "results"
CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

_spec = importlib.util.spec_from_file_location("openfda_mod", ROOT / "scripts" / "02_openfda_faers_ddi_and_labels.py")
assert _spec and _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

QUARTERS = ["2024Q3", "2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1", "2026Q2", "2026Q3"]
PN_START, AD_LEB_START, AD_NEMO_START = "20240812", "20240913", "20241213"
USER_AGENT = "IL31-OSMR-Type2-Neuroimmune-Atlas/1.0 (academic)"

DRUGS = {
    "NEMOLIZUMAB": ("NEMOLIZUMAB", "NEMLUVIO", "MITCHGA"),
    "DUPILUMAB": ("DUPILUMAB", "DUPIXENT"),
    "LEBRIKIZUMAB": ("LEBRIKIZUMAB", "EBGLYSS"),
    "TRALOKINUMAB": ("TRALOKINUMAB", "ADBRY", "ADTRALZA"),
}
EUROPEAN_COUNTRIES = {
    "EU", "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE",
    "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
    "GB", "UK", "CH", "NO", "IS", "LI",
}
HP_OCCP_CODES = {"MD", "PH", "OT", "HP"}
# In MedDRA v26-v28 (used in FDA FAERS), LLT "Prurigo nodularis" maps to PT "Neurodermatitis";
# a small minority of reports use PT "Prurigo". Actinic, gestational, and pigmentosa prurigo are excluded.
PN_EXACT = {"NEURODERMATITIS", "PRURIGO", "PRURIGO NODULARIS", "NODULAR PRURIGO"}
AD_EXACT = {"ATOPIC DERMATITIS", "DERMATITIS ATOPIC", "ATOPIC ECZEMA", "ECZEMA ATOPIC"}
AGE_UNIT = {"YR": "801", "MON": "802", "WK": "803", "DY": "804", "HR": "805", "DEC": "800"}
SERIOUS_OUTCOMES = {"DE", "LT", "HO", "DS", "CA", "RI", "OT"}
ALL_DDI_CODRUG_TOKENS = sorted({g.upper() for sc in mod.DDI_SCENARIOS for g in sc["codrug_generics"]})

BRANDS = [
    ("NEMLUVIO", "NEMOLIZUMAB"),
    ("EBGLYSS", "LEBRIKIZUMAB"),
    ("ADBRY", "TRALOKINUMAB"),
    ("DUPIXENT", "DUPILUMAB"),
]


def _member(zf: zipfile.ZipFile, kind: str) -> str:
    hits = [n for n in zf.namelist() if n.upper().endswith(f"{kind}.TXT") or re.search(rf"{kind}\d{{2}}Q\d\.TXT$", n.upper())]
    if not hits:
        hits = [n for n in zf.namelist() if kind in Path(n).name.upper() and n.upper().endswith(".TXT")]
    if not hits:
        raise RuntimeError(f"No {kind} file in {zf.filename}")
    return hits[0]


def _rows(zf: zipfile.ZipFile, kind: str):
    name = _member(zf, kind)
    raw = zf.read(name)
    text = raw.decode("latin-1", errors="replace")
    reader = csv.reader(io.StringIO(text), delimiter="$")
    header = [h.strip().lower() for h in next(reader)]
    for row in reader:
        if len(row) < len(header):
            row = row + [""] * (len(header) - len(row))
        yield dict(zip(header, (c.strip() for c in row)))


def _hit_drug(name: str, ai: str) -> list[str]:
    blob = f"{name} {ai}".upper()
    return [drug for drug, tokens in DRUGS.items() if any(tok in blob for tok in tokens)]


def _indi_family(pt: str) -> str:
    up = " ".join(pt.upper().split())
    if up in PN_EXACT:
        return "PN"
    if up in AD_EXACT:
        return "AD"
    return ""


def _hit_codrug(name: str, ai: str) -> bool:
    blob = f"{name} {ai}".upper()
    return any(tok in blob for tok in ALL_DDI_CODRUG_TOKENS)


def load_quarters() -> tuple[list[dict[str, Any]], str, int]:
    by_primary: dict[str, dict[str, Any]] = {}
    deleted_caseids: set[str] = set()
    for quarter in QUARTERS:
        path = CACHE / f"faers_ascii_{quarter}.zip"
        if not path.exists() or path.stat().st_size < 1_000_000:
            raise RuntimeError(f"Missing FAERS archive {path.name}")
        print("reading", quarter, flush=True)
        with zipfile.ZipFile(path) as zf:
            for dname in [n for n in zf.namelist() if "DELETE" in n.upper() and n.upper().endswith(".TXT")]:
                for line in zf.read(dname).decode("latin-1", errors="replace").splitlines():
                    cid = line.strip()
                    if cid.isdigit():
                        deleted_caseids.add(cid)
            indi_ids: dict[str, set[str]] = {}
            indi_seq: dict[tuple[str, str], list[tuple[str, str]]] = {}
            for row in _rows(zf, "INDI"):
                raw_pt = row.get("indi_pt", "")
                fam = _indi_family(raw_pt)
                if fam:
                    pid = row["primaryid"]
                    indi_ids.setdefault(pid, set()).add(fam)
                    indi_seq.setdefault((pid, row.get("indi_drug_seq", "")), []).append((fam, raw_pt.strip()))
            if not indi_ids:
                continue
            demo: dict[str, dict[str, str]] = {}
            for row in _rows(zf, "DEMO"):
                pid = row.get("primaryid", "")
                if pid not in indi_ids:
                    continue
                demo[pid] = row
            drugs: dict[str, list[dict[str, str]]] = {}
            for row in _rows(zf, "DRUG"):
                pid = row.get("primaryid", "")
                if pid in demo:
                    drugs.setdefault(pid, []).append(row)
            ther: dict[tuple[str, str], tuple[str, str]] = {}
            for row in _rows(zf, "THER"):
                pid = row.get("primaryid", "")
                if pid in demo:
                    seq = row.get("dsg_drug_seq", "")
                    sd = row.get("start_dt", "")
                    ed = row.get("end_dt", "")
                    if sd or ed:
                        prev_t = ther.get((pid, seq))
                        if prev_t is None or (len(sd) == 8 and len(prev_t[0]) != 8):
                            ther[(pid, seq)] = (sd, ed)
            reac: dict[str, list[str]] = {}
            for row in _rows(zf, "REAC"):
                pid = row.get("primaryid", "")
                if pid in demo and row.get("pt"):
                    reac.setdefault(pid, []).append(row["pt"])
            outc: dict[str, set[str]] = {}
            for row in _rows(zf, "OUTC"):
                pid = row.get("primaryid", "")
                if pid in demo and row.get("outc_cod"):
                    outc.setdefault(pid, set()).add(row["outc_cod"].upper())
        for pid, drow in demo.items():
            drug_rows = []
            saw_index = False
            saw_codrug = False
            for drug in drugs.get(pid, []):
                role = drug.get("role_cod", "").upper()
                char = "1" if role == "PS" else "3" if role == "I" else "2"
                seq = drug.get("drug_seq", "")
                fam_pairs = indi_seq.get((pid, seq), [])
                families = {fp[0] for fp in fam_pairs}
                indi_pts = {fp[0]: fp[1] for fp in fam_pairs}
                hits = _hit_drug(drug.get("drugname", ""), drug.get("prod_ai", ""))
                if hits:
                    saw_index = True
                if not saw_codrug and _hit_codrug(drug.get("drugname", ""), drug.get("prod_ai", "")):
                    saw_codrug = True
                sd, ed = ther.get((pid, seq), ("", ""))
                drug_rows.append(
                    {
                        "name": drug.get("drugname", ""),
                        "prod_ai": drug.get("prod_ai", ""),
                        "char": char,
                        "generics": hits,
                        "families": families,
                        "indi_pts": indi_pts,
                        "dose_form": drug.get("dose_form", ""),
                        "route": drug.get("route", ""),
                        "start_dt": sd,
                        "end_dt": ed,
                    }
                )
            if not (saw_index or saw_codrug):
                continue
            by_primary[pid] = {
                "primaryid": pid,
                "caseid": drow.get("caseid", ""),
                "caseversion": int(drow.get("caseversion") or 0),
                "fda_dt": drow.get("fda_dt") or drow.get("rept_dt") or "",
                "families": indi_ids.get(pid, set()),
                "saw_index": saw_index,
                "age": drow.get("age", ""),
                "age_cod": drow.get("age_cod", "").upper(),
                "sex": drow.get("sex", ""),
                "occp_cod": drow.get("occp_cod", "").upper(),
                "country": (
                    drow.get("occr_country", "")
                    if drow.get("occr_country", "").strip().upper() not in {"", "COUNTRY NOT SPECIFIED"}
                    else (
                        drow.get("reporter_country", "")
                        if drow.get("reporter_country", "").strip().upper() not in {"", "COUNTRY NOT SPECIFIED"}
                        else ""
                    )
                ),
                "drugs": drug_rows,
                "pts": reac.get(pid, []),
                "outcomes": outc.get(pid, set()),
                "quarter": quarter,
            }
    # Apply FDA official case deletions and retain latest case version only.
    best: dict[str, dict[str, Any]] = {}
    n_deleted = 0
    for rec in by_primary.values():
        cid = rec["caseid"]
        if cid in deleted_caseids:
            n_deleted += 1
            continue
        prev = best.get(cid)
        if prev is None or rec["caseversion"] > prev["caseversion"]:
            best[cid] = rec
    records = list(best.values())
    dates = [r["fda_dt"] for r in records if len(r["fda_dt"]) == 8 and r["fda_dt"].isdigit()]
    max_dt = max(dates) if dates else ""
    return records, max_dt, n_deleted


def to_slim(rec: dict[str, Any], family: str) -> dict[str, Any]:
    serious = "1" if rec["outcomes"] & SERIOUS_OUTCOMES else ""
    death = "1" if "DE" in rec["outcomes"] else ""
    drugs = []
    for drug in rec["drugs"]:
        ind_pt = drug["indi_pts"].get(family, "")
        gen_list = list(drug["generics"])
        if drug.get("prod_ai"):
            gen_list.append(drug["prod_ai"])
        drugs.append(
            {
                "medicinalproduct": drug["name"],
                "drugcharacterization": drug["char"],
                "drugindication": ind_pt,
                "drugdosageform": drug.get("dose_form", ""),
                "drugadministrationroute": drug.get("route", ""),
                "drugstartdate": drug.get("start_dt", ""),
                "drugenddate": drug.get("end_dt", ""),
                "openfda": {"generic_name": gen_list},
            }
        )
    sex = {"1": "1", "2": "2", "M": "1", "F": "2"}.get(rec["sex"].upper(), rec["sex"])
    return {
        "safetyreportid": rec["caseid"],
        "receivedate": rec["fda_dt"],
        "serious": serious,
        "seriousnessdeath": death,
        "occurcountry": rec["country"],
        "primarysourcecountry": rec["country"],
        "occp_cod": rec.get("occp_cod", ""),
        "patient": {
            "patientonsetage": rec["age"],
            "patientonsetageunit": AGE_UNIT.get(rec["age_cod"], rec["age_cod"]),
            "patientsex": sex,
            "reaction": [{"reactionmeddrapt": pt} for pt in rec["pts"]],
            "drug": drugs,
        },
    }


def in_window(rec: dict[str, Any], start: str, end: str) -> bool:
    day = rec["fda_dt"]
    return len(day) == 8 and day.isdigit() and start <= day <= end


def _summarize_demographics(
    records: list[dict[str, Any]],
    group_id: str,
    cohort: str,
    drug: str,
    scope: str,
) -> dict[str, Any]:
    n = len(records)
    n_us = n_jp = n_eu = n_other_non_us = n_missing_country = 0
    n_serious = n_death = 0
    n_md = n_hp = n_cn = n_other_occ = 0
    ages: list[float] = []
    for r in records:
        c = str(r.get("occurcountry") or r.get("primarysourcecountry") or "").upper().strip()
        if not c:
            n_missing_country += 1
        elif c == "US":
            n_us += 1
        elif c == "JP":
            n_jp += 1
        elif c in EUROPEAN_COUNTRIES:
            n_eu += 1
        else:
            n_other_non_us += 1
        if str(r.get("serious", "")).strip() == "1":
            n_serious += 1
        if str(r.get("seriousnessdeath", "")).strip() == "1":
            n_death += 1
        occ = str(r.get("occp_cod", "")).upper().strip()
        if occ == "MD":
            n_md += 1
            n_hp += 1
        elif occ in HP_OCCP_CODES:
            n_hp += 1
        elif occ == "CN":
            n_cn += 1
        else:
            n_other_occ += 1
        age_yr = mod._age_in_years(r)
        if age_yr is not None:
            ages.append(age_yr)
    n_non_us = n_jp + n_eu + n_other_non_us
    arr = np.array(ages, dtype=float) if ages else np.array([], dtype=float)
    n_age = int(len(arr))
    n_ge60 = int((arr >= 60.0).sum()) if n_age else 0
    n_ge65 = int((arr >= 65.0).sum()) if n_age else 0

    def _pct(k: int, denom: int) -> float:
        return round(100.0 * k / denom, 2) if denom else float("nan")

    return {
        "group_id": group_id,
        "cohort": cohort,
        "drug": drug,
        "scope": scope,
        "n_total": n,
        "n_us": n_us,
        "us_pct": _pct(n_us, n),
        "n_non_us": n_non_us,
        "non_us_pct": _pct(n_non_us, n),
        "n_jp": n_jp,
        "jp_pct": _pct(n_jp, n),
        "n_eu": n_eu,
        "eu_pct": _pct(n_eu, n),
        "n_other_non_us": n_other_non_us,
        "n_missing_country": n_missing_country,
        "n_serious": n_serious,
        "serious_pct": _pct(n_serious, n),
        "n_death": n_death,
        "death_pct": _pct(n_death, n),
        "n_md": n_md,
        "md_pct": _pct(n_md, n),
        "n_hp": n_hp,
        "hp_pct": _pct(n_hp, n),
        "n_cn": n_cn,
        "cn_pct": _pct(n_cn, n),
        "n_other_or_missing_occ": n_other_occ,
        "n_with_age": n_age,
        "median_age_yr": round(float(np.median(arr)), 1) if n_age else float("nan"),
        "age_iqr_low": round(float(np.percentile(arr, 25)), 1) if n_age else float("nan"),
        "age_iqr_high": round(float(np.percentile(arr, 75)), 1) if n_age else float("nan"),
        "n_age_ge60": n_ge60,
        "age_ge60_pct": _pct(n_ge60, n_age),
        "n_age_ge65": n_ge65,
        "age_ge65_pct": _pct(n_ge65, n_age),
    }


def analyze(records: list[dict[str, Any]], max_dt: str, n_deleted: int = 0) -> None:
    end = max_dt or "20260930"
    index_records = [r for r in records if r.get("saw_index")]
    n_index_post_20240812 = sum(1 for r in index_records if in_window(r, PN_START, end))
    n_codrug_only_bg = sum(1 for r in records if not r.get("saw_index"))
    n_index_pre_20240812 = sum(1 for r in index_records if not in_window(r, PN_START, end))
    cohorts = {
        "PN_20240812": ("PN", PN_START, ["NEMOLIZUMAB", "DUPILUMAB"], mod.PN_INDICATIONS),
        "AD_20241213": ("AD", AD_NEMO_START, ["NEMOLIZUMAB", "LEBRIKIZUMAB", "TRALOKINUMAB", "DUPILUMAB"], mod.AD_INDICATIONS),
        "AD_20240913": ("AD", AD_LEB_START, ["LEBRIKIZUMAB", "TRALOKINUMAB", "DUPILUMAB"], mod.AD_INDICATIONS),
    }
    stored: dict[tuple[str, str], list[dict[str, Any]]] = {}
    stratum_rows = []
    align_rows = []
    pn_term_audit: dict[str, dict[str, int]] = {}
    for tag, (family, start, drugs, ind_set) in cohorts.items():
        pool = [to_slim(r, family) for r in index_records if family in r["families"] and in_window(r, start, end)]
        for drug in drugs:
            subset = [r for r in pool if mod._record_matches_drug(r, drug)]
            aligned_subset = [
                r for r in subset
                if mod._record_matches_drug(r, drug) and mod._record_matches_indication(r, drug, ind_set, "report_level_indication")
            ]
            n_misaligned = len(subset) - len(aligned_subset)
            if n_misaligned:
                raise RuntimeError(f"ASCII classifier mismatch {tag} {drug}: {n_misaligned}")
            align_frac = round(len(aligned_subset) / len(subset), 6) if subset else float("nan")
            stored[(tag, drug)] = aligned_subset
            years: dict[str, int] = {}
            matched_terms: set[str] = set()
            us_n = 0
            prurigo_literal_n = 0
            for r in aligned_subset:
                years[r["receivedate"][:4]] = years.get(r["receivedate"][:4], 0) + 1
                if str(r.get("occurcountry", "")).upper() == "US":
                    us_n += 1
                pts_r = {mod._norm_ind(d.get("drugindication")) for d in r["patient"]["drug"] if mod._norm_ind(d.get("drugindication")) in ind_set}
                matched_terms.update(pts_r)
                if "PRURIGO" in pts_r or "PRURIGO NODULARIS" in pts_r:
                    prurigo_literal_n += 1
            if family == "PN":
                pn_term_audit[drug] = {"n_total": len(aligned_subset), "n_us": us_n, "us_pct": round(100.0 * us_n / len(aligned_subset), 1) if aligned_subset else 0.0, "n_literal_prurigo": prurigo_literal_n}
            stratum_rows.append({"cohort": tag, "family": family, "drug": drug, "n_reports": len(aligned_subset), "window_start": start, "window_end": end, "year_counts": str(dict(sorted(years.items()))), "snapshot_last_updated": end, "data_source": "FAERS ASCII 2024Q3-2026Q3"})
            align_rows.append({"cohort": tag, "drug": drug, "n_reports": len(aligned_subset), "n_misaligned": n_misaligned, "alignment_fraction": align_frac, "window_start": start, "window_end": end, "indication_terms": " | ".join(sorted(matched_terms)) or family})
    # Also compute AD-only biologic Neurodermatitis crossover rate (empirical specificity bound).
    ad_only_nd_audit: dict[str, dict[str, Any]] = {}
    for drug in ("LEBRIKIZUMAB", "TRALOKINUMAB"):
        pn_n = sum(1 for r in index_records if "PN" in r["families"] and in_window(r, PN_START, end) and any(drug in d["generics"] for d in r["drugs"]))
        ad_n = sum(1 for r in index_records if "AD" in r["families"] and in_window(r, PN_START, end) and any(drug in d["generics"] for d in r["drugs"]))
        ad_only_nd_audit[drug] = {"n_pn_term": pn_n, "n_ad_term": ad_n, "pn_to_ad_pct": round(100.0 * pn_n / ad_n, 2) if ad_n else 0.0}

    comparisons = [
        ("PN_nemo_vs_dupi", "PN_20240812", "NEMOLIZUMAB", "DUPILUMAB", "Prurigo nodularis (MedDRA PT Neurodermatitis / Prurigo)", mod.PN_INDICATIONS),
        ("AD_nemo_vs_leb", "AD_20241213", "NEMOLIZUMAB", "LEBRIKIZUMAB", "Atopic dermatitis, nemolizumab window", mod.AD_INDICATIONS),
        ("AD_nemo_vs_tral", "AD_20241213", "NEMOLIZUMAB", "TRALOKINUMAB", "Atopic dermatitis, nemolizumab window", mod.AD_INDICATIONS),
        ("AD_nemo_vs_dupi", "AD_20241213", "NEMOLIZUMAB", "DUPILUMAB", "Atopic dermatitis, nemolizumab window", mod.AD_INDICATIONS),
        ("AD_leb_vs_tral", "AD_20240913", "LEBRIKIZUMAB", "TRALOKINUMAB", "Atopic dermatitis, lebrikizumab window", mod.AD_INDICATIONS),
        ("AD_leb_vs_dupi", "AD_20240913", "LEBRIKIZUMAB", "DUPILUMAB", "Atopic dermatitis, lebrikizumab window", mod.AD_INDICATIONS),
    ]
    endpoint_rows, sens_rows, dur_rows, demo_rows = [], [], [], []
    suspect_pairs: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], str, str, str]] = {}
    for cid, tag, a, b, stratum, ind_set in comparisons:
        rec_a, rec_b, n_shared = mod._drop_overlap(stored[(tag, a)], stored[(tag, b)])
        window = f"{cohorts[tag][1]}-{end}"
        note = "Quarterly ASCII extract through 2026Q3 (FDA DELETE applied + latest caseversion); launch-year Weber reporting still applies"
        if cid == "PN_nemo_vs_dupi":
            us_a = [r for r in rec_a if str(r.get("occurcountry", "")).upper() == "US"]
            us_b = [r for r in rec_b if str(r.get("occurcountry", "")).upper() == "US"]
            max_cross = max(v["pn_to_ad_pct"] for v in ad_only_nd_audit.values())
            note = f"MedDRA LLT Prurigo nodularis maps to PT Neurodermatitis; US-only sensitivity retains {len(us_a)}/{len(rec_a)} nemolizumab and {len(us_b)}/{len(rec_b)} dupilumab cases; AD-only lebrikizumab/tralokinumab crossover <={max_cross:.2f}%"
        sens_rows.append({"comparison_id": cid, "n_shared_safetyreportids_excluded": n_shared, "n_a_after": len(rec_a), "n_b_after": len(rec_b), "weber_note": note})
        for tier in ("report_level_indication", "drug_entry_indication", "drug_entry_suspect_char1"):
            fa = [r for r in rec_a if mod._record_matches_indication(r, a, ind_set, tier)]
            fb = [r for r in rec_b if mod._record_matches_indication(r, b, ind_set, tier)]
            endpoint_rows.extend(mod._run_pairwise_endpoints(cid, stratum, a, b, fa, fb, tier, window))
            if tier == "drug_entry_suspect_char1":
                suspect_pairs[cid] = (fa, fb, a, b, window)
                demo_rows.append(_summarize_demographics(fa, f"{cid}_{a}_global", tag, a, "suspect_global"))
                demo_rows.append(_summarize_demographics(fb, f"{cid}_{b}_global", tag, b, "suspect_global"))
                fa_us = [r for r in fa if str(r.get("occurcountry", "")).upper() == "US"]
                fb_us = [r for r in fb if str(r.get("occurcountry", "")).upper() == "US"]
                demo_rows.append(_summarize_demographics(fa_us, f"{cid}_{a}_US", tag, a, "suspect_US_only"))
                demo_rows.append(_summarize_demographics(fb_us, f"{cid}_{b}_US", tag, b, "suspect_US_only"))
        for drug, recs in ((a, rec_a), (b, rec_b)):
            dur = mod._duration(recs, drug)
            dur_rows.append({"comparison_id": cid, "drug": drug, **dur, "duration_definition": "median start-to-stop/receipt duration from FAERS THER START_DT/END_DT or DEMO FDA_DT (n with dates / n reports; not time-to-onset)"})

    # Pemphigoid case demographic profiles (100% CSV-backed for country, occp_cod, serious, age).
    for cid_src, tag_src in [("PN_nemo_vs_dupi", "PN_20240812"), ("AD_nemo_vs_dupi", "AD_20241213"), ("AD_nemo_vs_leb", "AD_20241213")]:
        fa, fb, a, b, _ = suspect_pairs[cid_src]
        pa = [r for r in fa if mod._record_matches_endpoint(r, "pt_set", mod.PEMPHIGOID_PT)]
        pb = [r for r in fb if mod._record_matches_endpoint(r, "pt_set", mod.PEMPHIGOID_PT)]
        demo_rows.append(_summarize_demographics(pa, f"{cid_src}_{a}_pemphigoid_global", tag_src, a, "pemphigoid_pt_global"))
        demo_rows.append(_summarize_demographics(pb, f"{cid_src}_{b}_pemphigoid_global", tag_src, b, "pemphigoid_pt_global"))
        pa_us = [r for r in pa if str(r.get("occurcountry", "")).upper() == "US"]
        demo_rows.append(_summarize_demographics(pa_us, f"{cid_src}_{a}_pemphigoid_US", tag_src, a, "pemphigoid_pt_US_only"))

    # Comprehensive sensitivity comparisons at primary-suspect tier:
    # US-only, age-stratified (>=60 yr and >=65 yr), seriousness-restricted (serious=1), and combined strata.
    def _is_us(r: dict[str, Any]) -> bool:
        return str(r.get("occurcountry", "")).upper() == "US"

    def _is_serious(r: dict[str, Any]) -> bool:
        return str(r.get("serious", "")).strip() == "1"

    def _age_ge(r: dict[str, Any], thresh: float) -> bool:
        yr = mod._age_in_years(r)
        return yr is not None and yr >= thresh

    sens_specs = [
        ("PN_nemo_vs_dupi", "PN_nemo_vs_dupi_US_sens", "Prurigo nodularis US-only sensitivity", _is_us),
        ("AD_nemo_vs_dupi", "AD_nemo_vs_dupi_US_sens", "Atopic dermatitis US-only sensitivity", _is_us),
        ("AD_leb_vs_dupi", "AD_leb_vs_dupi_US_sens", "Atopic dermatitis US-only sensitivity (lebrikizumab vs dupilumab)", _is_us),
        ("AD_nemo_vs_leb", "AD_nemo_vs_leb_US_sens", "Atopic dermatitis US-only sensitivity (nemolizumab vs lebrikizumab)", _is_us),
        ("PN_nemo_vs_dupi", "PN_nemo_vs_dupi_age60_sens", "Prurigo nodularis age >=60 yr sensitivity", lambda r: _age_ge(r, 60.0)),
        ("AD_nemo_vs_dupi", "AD_nemo_vs_dupi_age60_sens", "Atopic dermatitis age >=60 yr sensitivity", lambda r: _age_ge(r, 60.0)),
        ("AD_nemo_vs_leb", "AD_nemo_vs_leb_age60_sens", "Atopic dermatitis age >=60 yr sensitivity (nemolizumab vs lebrikizumab)", lambda r: _age_ge(r, 60.0)),
        ("PN_nemo_vs_dupi", "PN_nemo_vs_dupi_age65_sens", "Prurigo nodularis age >=65 yr sensitivity", lambda r: _age_ge(r, 65.0)),
        ("AD_nemo_vs_dupi", "AD_nemo_vs_dupi_age65_sens", "Atopic dermatitis age >=65 yr sensitivity", lambda r: _age_ge(r, 65.0)),
        ("PN_nemo_vs_dupi", "PN_nemo_vs_dupi_US_age60_sens", "Prurigo nodularis US-only age >=60 yr sensitivity", lambda r: _is_us(r) and _age_ge(r, 60.0)),
        ("AD_nemo_vs_dupi", "AD_nemo_vs_dupi_US_age60_sens", "Atopic dermatitis US-only age >=60 yr sensitivity", lambda r: _is_us(r) and _age_ge(r, 60.0)),
        ("PN_nemo_vs_dupi", "PN_nemo_vs_dupi_serious_sens", "Prurigo nodularis serious-only (serious=1) sensitivity", _is_serious),
        ("AD_nemo_vs_dupi", "AD_nemo_vs_dupi_serious_sens", "Atopic dermatitis serious-only (serious=1) sensitivity", _is_serious),
        ("AD_nemo_vs_leb", "AD_nemo_vs_leb_serious_sens", "Atopic dermatitis serious-only (serious=1) sensitivity (nemolizumab vs lebrikizumab)", _is_serious),
        ("AD_leb_vs_dupi", "AD_leb_vs_dupi_serious_sens", "Atopic dermatitis serious-only (serious=1) sensitivity (lebrikizumab vs dupilumab)", _is_serious),
        ("PN_nemo_vs_dupi", "PN_nemo_vs_dupi_US_serious_sens", "Prurigo nodularis US-only serious-only sensitivity", lambda r: _is_us(r) and _is_serious(r)),
        ("AD_nemo_vs_dupi", "AD_nemo_vs_dupi_US_serious_sens", "Atopic dermatitis US-only serious-only sensitivity", lambda r: _is_us(r) and _is_serious(r)),
    ]
    for src_cid, out_cid, label, pred in sens_specs:
        fa, fb, a, b, win = suspect_pairs[src_cid]
        sa = [r for r in fa if pred(r)]
        sb = [r for r in fb if pred(r)]
        endpoint_rows.extend(mod._run_pairwise_endpoints(out_cid, label, a, b, sa, sb, "drug_entry_suspect_char1", win))

    df_ep = mod._bh_frame(pd.DataFrame(endpoint_rows))
    df_ep.to_csv(RESULTS / "faers_head_to_head_endpoints.csv", index=False)
    pd.DataFrame(stratum_rows).to_csv(RESULTS / "faers_stratum_summary.csv", index=False)
    pd.DataFrame(align_rows).to_csv(RESULTS / "faers_query_alignment.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(RESULTS / "faers_sensitivity_audit.csv", index=False)
    pd.DataFrame(dur_rows).to_csv(RESULTS / "faers_duration_summary.csv", index=False)
    pd.DataFrame(demo_rows).to_csv(RESULTS / "faers_cohort_demographics.csv", index=False)
    # Co-therapy inside the same ASCII records. Background is the indication cohort with the co-drug and without the index drug.
    ddi_rows = []
    pool_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for sc in mod.DDI_SCENARIOS:
        start, family = sc["window"]
        ind_set = mod.PN_INDICATIONS if family == "PN" else mod.AD_INDICATIONS
        if (start, family) not in pool_cache:
            pool_cache[(start, family)] = [to_slim(r, family) for r in records if family in r["families"] and in_window(r, start, end)]
        pool = pool_cache[(start, family)]
        raw_exposed, exposed, index_only, bg_pool = [], [], [], []
        for r in pool:
            has_idx = mod._record_matches_drug(r, sc["index_drug"])
            has_co, _ = mod._record_has_systemic_codrug(r, sc["codrug_generics"])
            if has_idx and has_co:
                raw_exposed.append(r)
                if mod._record_matches_indication(r, sc["index_drug"], ind_set, "report_level_indication"):
                    exposed.append(r)
            elif has_idx and not has_co:
                index_only.append(r)
            elif (not has_idx) and has_co:
                bg_pool.append(r)
        a_ev = sum(1 for r in exposed if mod._record_matches_endpoint(r, sc["event_mode"], sc["event_pts"]))
        c_ev = sum(1 for r in index_only if mod._record_matches_endpoint(r, sc["event_mode"], sc["event_pts"]))
        bg_ev = sum(1 for r in bg_pool if mod._record_matches_endpoint(r, sc["event_mode"], sc["event_pts"]))
        bg_n = len(bg_pool)
        res = mod.safe_fisher_2x2(a_ev, len(exposed) - a_ev, c_ev, len(index_only) - c_ev)
        clusters = mod._deduplicate_patient_clusters(exposed, sc["event_pts"], sc["event_mode"])
        q_align = round(len(exposed) / len(raw_exposed), 6) if raw_exposed else float("nan")
        ddi_rows.append(
            {
                "ddi_id": sc["ddi_id"],
                "index_drug": sc["index_drug"],
                "codrug_label": sc["codrug_label"],
                "event_label": sc["event_label"],
                "negative_control": sc["negative_control"],
                "label_anchor": sc["label_anchor"],
                "window_start": start,
                "window_end": end,
                "indication_family": family,
                "n_exposed": len(exposed),
                "n_exposed_events": a_ev,
                "n_index_without_codrug": len(index_only),
                "n_index_without_codrug_events": c_ev,
                "or_reported": res["or_reported"],
                "ci95_low": res["ci95_low"],
                "ci95_high": res["ci95_high"],
                "fisher_p": res["fisher_p"],
                "or_method": res["or_method"],
                "proportion_ratio": res["proportion_ratio"],
                "query_alignment_fraction": q_align,
                "background_codrug_without_index_events": bg_ev,
                "background_codrug_without_index_total": bg_n,
                "background_pct": round(100.0 * bg_ev / bg_n, 3) if bg_n else float("nan"),
                "cluster_n": clusters["n_clusters"],
                "cluster_event_n": clusters["a_clusters"],
                "cluster_n_collapsed": clusters["n_collapsed"],
                "cluster_max_size": clusters["max_cluster_size"],
                "cluster_note": "Exposed-arm heuristic union-find on deduplicated FAERS caseids: links same-country pairs if (same age+unit+sex and (Jaccard>=0.40 or shared_PTs>=5)) OR (Jaccard>=0.70 with >=3 PTs each, independent of age/sex); susceptible to transitive mega-chaining in large respiratory cohorts.",
                "data_source": "FAERS ASCII 2024Q3-2026Q3",
            }
        )
    ddi = pd.DataFrame(ddi_rows)
    if len(ddi) and ddi["fisher_p"].notna().any():
        from statsmodels.stats.multitest import multipletests
        ok = ddi.index[np.isfinite(ddi["fisher_p"].astype(float))]
        q = np.full(len(ddi), np.nan)
        if len(ok):
            _, qq, _, _ = multipletests(ddi.loc[ok, "fisher_p"].astype(float), method="fdr_bh")
            q[list(ok)] = qq
        ddi["fdr_bh"] = q
    ddi.to_csv(RESULTS / "faers_ddi_forensics.csv", index=False)
    (RESULTS / "faers_summary.json").write_text(
        json.dumps(
            {
                "data_source": "FDA FAERS ASCII quarterly files 2024Q3-2026Q3",
                "openfda_api": "HTTP 429 OVER_RATE_LIMIT; Retry-After indicated the unauthenticated daily quota",
                "extract_max_fda_dt": end,
                "window_requested_end": "20261231",
                "quarter_2026Q4": "not posted",
                "n_deleted_primaryids_excluded": int(n_deleted),
                "n_total_indicated_pool_all_dates": int(len(records)),
                "n_index_biologic_all_dates": int(len(index_records)),
                "n_index_biologic_post_20240812": int(n_index_post_20240812),
                "n_codrug_only_background_pool": int(n_codrug_only_bg),
                "n_index_pre_20240812_excluded": int(n_index_pre_20240812),
                "n_endpoint_rows": int(len(df_ep)),
                "n_ddi_scenarios": int(len(ddi)),
                "n_demographic_profiles": int(len(demo_rows)),
                "pn_meddra_audit": pn_term_audit,
                "ad_only_neurodermatitis_specificity_bound": ad_only_nd_audit,
                "serious_definition": "Any FAERS outcome code DE, LT, HO, DS, CA, RI, or OT",
                "suspect_definition": "role_cod PS mapped to drugcharacterization 1",
                "brand_tokens_matched": {k: list(v) for k, v in DRUGS.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(pd.DataFrame(stratum_rows)[["cohort", "drug", "n_reports"]].to_string(index=False))


def _section_text(root, code: str) -> str:
    ns = {"hl7": "urn:hl7-org:v3"}
    for sec in root.findall(".//hl7:section", ns):
        el = sec.find("hl7:code", ns)
        if el is not None and el.attrib.get("code") == code:
            return " ".join(" ".join(sec.itertext()).split())
    return ""


def audit_dailymed() -> None:
    import xml.etree.ElementTree as ET
    rows = []
    excerpts = {}
    for brand, generic in BRANDS:
        search = requests.get(
            "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json",
            params={"drug_name": brand, "pagesize": 5},
            headers={"User-Agent": USER_AGENT},
            timeout=40,
        )
        search.raise_for_status()
        data = search.json().get("data") or []
        if not data:
            raise RuntimeError(f"DailyMed has no SPL for {brand}")
        chosen = data[0]
        setid = chosen["setid"]
        xml_path = CACHE / f"dailymed_{setid}.xml"
        if not xml_path.exists():
            xml = requests.get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml", headers={"User-Agent": USER_AGENT}, timeout=60)
            xml.raise_for_status()
            xml_path.write_bytes(xml.content)
        root = ET.fromstring(xml_path.read_text(encoding="utf-8", errors="replace"))
        ind = _section_text(root, "34067-9")
        wp = _section_text(root, "43685-7")
        ddi = _section_text(root, "34073-7")
        bw = _section_text(root, "34066-1")
        ci = _section_text(root, "34070-3")
        blob = " ".join([ind, wp, ddi, ci, bw])
        initial = re.search(r"Initial U\.S\. Approval:\s*(\d{4})", blob)
        app = re.search(r"\b(BLA|NDA)\s*([0-9]{6})\b", blob, re.I)
        n_ind, ind_titles = mod._count_fda_indications(ind)
        rows.append(
            {
                "brand": brand,
                "generic": generic,
                "application_number": (app.group(1).upper() + app.group(2)) if app else "",
                "sponsor": "",
                "original_fda_approval_date": initial.group(1) if initial else "",
                "expected_dates_present": "",
                "approval_dates_2025_2026": "",
                "n_approval_submissions": "",
                "n_fda_indications": n_ind,
                "indication_sections": "; ".join(ind_titles),
                "label_effective_date": chosen.get("published_date", ""),
                "spl_set_id": setid,
                "source": "DailyMed SPL XML v2; OpenFDA label.json unavailable (HTTP 429 daily quota)",
                "indications_chars": len(ind),
                "warnings_chars": len(wp),
                "drug_interactions_chars": len(ddi),
                "has_boxed_warning": bool(bw.strip()),
                "label_mentions_prurigo_nodularis": "prurigo" in ind.lower(),
                "label_mentions_atopic_dermatitis": "atopic dermatitis" in ind.lower(),
                "label_mentions_bullous_pemphigoid": "pemphigoid" in ind.lower(),
                "label_mentions_csu": "urticaria" in ind.lower(),
                "label_mentions_copd": bool(re.search(r"chronic obstructive|COPD", ind, re.I)),
                "sec5_hypersensitivity": bool(mod.LABEL_HYPERSENS_RE.search(wp)),
                "sec5_conjunctivitis_or_keratitis": bool(mod.LABEL_CONJUNCTIVITIS_RE.search(wp)),
                "sec5_eosinophilic": bool(mod.LABEL_EOSINOPHIL_RE.search(wp)),
                "sec5_psoriasis": bool(mod.LABEL_PSORIASIS_RE.search(wp)),
                "sec5_arthralgia": bool(mod.LABEL_ARTHRALGIA_RE.search(wp)),
                "sec5_parasitic": bool(mod.LABEL_PARASITE_RE.search(wp)),
                "sec5_live_vaccines": bool(mod.LABEL_LIVE_VACCINE_RE.search(blob)),
                "sec5_asthma": bool(mod.LABEL_ASTHMA_RE.search(wp)),
                "sec5_corticosteroid_reduction": bool(mod.LABEL_STEROID_REDUCTION_RE.search(wp)),
                "sec5_dermatitis_flare_language": bool(mod.LABEL_FLARE_RE.search(wp)),
                "sec5_pemphigoid_language": bool(mod.LABEL_PEMPHIGOID_RE.search(blob)),
                "sec7_cyp450": bool(mod.LABEL_CYP450_RE.search(ddi)),
                "sec7_live_vaccines": bool(mod.LABEL_LIVE_VACCINE_RE.search(ddi) or mod.LABEL_LIVE_VACCINE_RE.search(wp)),
            }
        )
        excerpts[brand] = {"spl_set_id": setid, "published_date": chosen.get("published_date", ""), "indications_and_usage_full": ind, "warnings_precautions_full": wp, "drug_interactions_full": ddi, "boxed_warning_full": bw}
        print(brand, setid, chosen.get("published_date"), "initial", initial.group(1) if initial else "", "app", rows[-1]["application_number"])
    df_lab = pd.DataFrame(rows)
    df_lab.to_csv(RESULTS / "fda_2026_labels_audit.csv", index=False)
    df_lab.to_csv(RESULTS / "fda_label_warnings.csv", index=False)
    (RESULTS / "fda_2026_label_excerpts.json").write_text(json.dumps(excerpts), encoding="utf-8")


def sync_label_warnings_from_excerpts() -> None:
    """Enrich preserved OpenFDA+DailyMed label table with Section 5.7 Psoriasis and exact Section 1 indication counts."""
    label_path = RESULTS / "fda_2026_labels_audit.csv"
    exc_path = RESULTS / "fda_2026_label_excerpts.json"
    if not (label_path.exists() and exc_path.exists()):
        return
    df = pd.read_csv(label_path)
    excerpts = json.loads(exc_path.read_text(encoding="utf-8"))
    n_inds, ind_secs, sec5_pso, sec5_steroid = [], [], [], []
    for _, r in df.iterrows():
        brand = str(r["brand"])
        ex = excerpts.get(brand, {})
        ind = str(ex.get("indications_and_usage_full", ""))
        wp = str(ex.get("warnings_precautions_full", ""))
        n_ind, titles = mod._count_fda_indications(ind)
        n_inds.append(n_ind)
        ind_secs.append("; ".join(titles))
        sec5_pso.append(bool(mod.LABEL_PSORIASIS_RE.search(wp)))
        sec5_steroid.append(bool(mod.LABEL_STEROID_REDUCTION_RE.search(wp)))
    df["n_fda_indications"] = n_inds
    df["indication_sections"] = ind_secs
    df["sec5_psoriasis"] = sec5_pso
    df["sec5_corticosteroid_reduction"] = sec5_steroid
    df.to_csv(label_path, index=False)
    df.to_csv(RESULTS / "fda_label_warnings.csv", index=False)


def main() -> None:
    # Keep the OpenFDA label table if a previous live pull already wrote it, then enrich Section 5.7/indication counts.
    label_path = RESULTS / "fda_2026_labels_audit.csv"
    if not (label_path.exists() and "OpenFDA" in label_path.read_text(encoding="utf-8")[:2500]):
        audit_dailymed()
    else:
        sync_label_warnings_from_excerpts()
    records, max_dt, n_deleted = load_quarters()
    print("deduped indicated reports", len(records), "deleted excluded", n_deleted, "max fda_dt", max_dt, flush=True)
    analyze(records, max_dt, n_deleted)


if __name__ == "__main__":
    main()
