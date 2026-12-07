#!/usr/bin/env python3
"""Untruncated FDA labels and disjoint, indication-restricted FAERS comparisons
for nemolizumab, dupilumab, lebrikizumab, and tralokinumab.

Reporting odds ratios are disproportionality statistics. They are not incidence
and they do not establish causality.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import math
import os
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

try:
    import certifi

    _SSL_CTX: ssl.SSLContext | None = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _SSL_CTX = None

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "openfda"
RESULTS_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "IL31-OSMR-Type2-Neuroimmune-Atlas/1.0 (academic)"
CACHE_SCHEMA_VERSION = "v1_il31_ageunit"
SNAPSHOT_END = "20261231"

LABEL_CYP450_RE = re.compile(r"(cyp\s*450|cyp450|cytochrome\s+p450)", re.I)
LABEL_LIVE_VACCINE_RE = re.compile(r"live\s+(?:or\s+live[- ]attenuated\s+)?vaccines?", re.I)
LABEL_CONJUNCTIVITIS_RE = re.compile(r"conjunctivitis|keratitis|dry\s+eye", re.I)
LABEL_EOSINOPHIL_RE = re.compile(r"eosinophil", re.I)
LABEL_ARTHRALGIA_RE = re.compile(r"arthralgia|enthesitis", re.I)
LABEL_PARASITE_RE = re.compile(r"parasitic|helminth", re.I)
LABEL_HYPERSENS_RE = re.compile(r"hypersensitivity|anaphylax", re.I)
LABEL_ASTHMA_RE = re.compile(r"\basthma\b|bronchospasm", re.I)
LABEL_FLARE_RE = re.compile(r"(atopic\s+dermatitis|eczema).{0,80}(flare|worsen)|paradox", re.I)
LABEL_PEMPHIGOID_RE = re.compile(r"pemphigoid|blister", re.I)
LABEL_PSORIASIS_RE = re.compile(r"\bpsoriasis\b|psoriatic", re.I)
LABEL_STEROID_REDUCTION_RE = re.compile(r"corticosteroid\s+dosage|reduction\s+of\s+corticosteroid", re.I)

DRUG_MATCH_TOKENS = {
    "NEMOLIZUMAB": ("NEMOLIZUMAB", "NEMOLIZUMAB-ILTO", "NEMLUVIO", "MITCHGA"),
    "DUPILUMAB": ("DUPILUMAB", "DUPIXENT"),
    "LEBRIKIZUMAB": ("LEBRIKIZUMAB", "LEBRIKIZUMAB-LBKZ", "EBGLYSS"),
    "TRALOKINUMAB": ("TRALOKINUMAB", "TRALOKINUMAB-LDRM", "ADBRY", "ADTRALZA"),
}

BRANDS = [
    {"brand": "NEMLUVIO", "generic": "NEMOLIZUMAB", "key": "NEMOLIZUMAB"},
    {"brand": "EBGLYSS", "generic": "LEBRIKIZUMAB", "key": "LEBRIKIZUMAB"},
    {"brand": "ADBRY", "generic": "TRALOKINUMAB", "key": "TRALOKINUMAB"},
    {"brand": "DUPIXENT", "generic": "DUPILUMAB", "key": "DUPILUMAB"},
]

# Milestone dates that must appear among live Drugs@FDA AP submission_status_date
# values for the brand. The table writes those live dates; it does not invent one
# when the API omits it. Nemluvio atopic dermatitis is BLA761391, separate from
# the prurigo nodularis BLA761390. Adbry original action is 2021-12-27.
EXPECTED_APPROVAL_DATES = {
    "NEMLUVIO": ["2024-08-12", "2024-12-13"],
    "EBGLYSS": ["2024-09-13"],
    "ADBRY": ["2021-12-27"],
    "DUPIXENT": ["2017-03-28", "2022-09-28"],
}

# In MedDRA (v26-v28), LLT "Prurigo nodularis" maps to PT "Neurodermatitis", while a small
# minority of reports use PT "Prurigo". Actinic, gestational, and pigmentosa prurigo are excluded.
PN_KEYWORDS = ("prurigo nodularis", "nodular prurigo", "prurigo", "neurodermatitis")
PN_TERM_EXCLUSIONS = ("actinic", "gestation", "pigmentosa")
AD_KEYWORDS = ("atopic dermatitis", "dermatitis atopic", "atopic eczema", "eczema atopic")

PEMPHIGOID_PT = {"PEMPHIGOID"}
PEMPHIGOID_CLUSTER = {"PEMPHIGOID", "BULLOUS PEMPHIGOID", "PEMPHIGOID GESTATIONIS", "MUCOUS MEMBRANE PEMPHIGOID"}
PSORIASIS_PT = {"PSORIASIS"}
PSORIASIS_CLUSTER = {"PSORIASIS", "PSORIASIS VULGARIS", "GUTTATE PSORIASIS", "PUSTULAR PSORIASIS", "DERMATITIS PSORIASIFORM", "PARADOXICAL PSORIASIS"}
ASTHMA_PT = {"ASTHMA"}
ASTHMA_CLUSTER = {"ASTHMA", "BRONCHOSPASM", "ASTHMA-CHRONIC OBSTRUCTIVE PULMONARY DISEASE OVERLAP SYNDROME", "STATUS ASTHMATICUS", "WHEEZING"}
EDEMA_PT = {"OEDEMA PERIPHERAL"}
EDEMA_CLUSTER = {"OEDEMA PERIPHERAL", "PERIPHERAL SWELLING", "OEDEMA", "GENERALISED OEDEMA", "FACE OEDEMA"}
FLARE_PT = {"DERMATITIS ATOPIC"}
FLARE_CLUSTER = {"DERMATITIS ATOPIC", "ECZEMA", "ATOPIC DERMATITIS", "DERMATITIS", "SKIN FISSURES", "PRURITUS"}
CONJUNCTIVITIS_PT = {"CONJUNCTIVITIS"}
DRY_EYE_PT = {"DRY EYE"}
KERATITIS_PT = {"KERATITIS"}
OCULAR_CLUSTER = {"CONJUNCTIVITIS", "CONJUNCTIVITIS ALLERGIC", "CONJUNCTIVITIS BACTERIAL", "DRY EYE", "KERATITIS", "ULCERATIVE KERATITIS", "EYE PRURITUS", "LACRIMATION INCREASED", "OCULAR HYPERAEMIA", "BLEPHARITIS"}
ERYTHEMA_PT = {"ERYTHEMA"}
ERYTHEMA_CLUSTER = {"ERYTHEMA", "FLUSHING", "SKIN BURNING SENSATION", "DERMATITIS EXFOLIATIVE", "GENERALISED ERYTHEMA"}
ARTHRALGIA_PT = {"ARTHRALGIA"}
ARTHRALGIA_CLUSTER = {"ARTHRALGIA", "ENTHESITIS", "ARTHRITIS", "JOINT SWELLING", "JOINT STIFFNESS", "MYALGIA"}
HERPES_PT = {"ECZEMA HERPETICUM"}
HERPES_CLUSTER = {"ECZEMA HERPETICUM", "HERPES SIMPLEX", "ORAL HERPES", "HERPES OPHTHALMICUS", "HERPES VIRUS INFECTION", "OPHTHALMIC HERPES SIMPLEX", "KAPOSI'S VARICELLIFORM ERUPTION"}
HYPERSENS_PT = {"HYPERSENSITIVITY"}
HYPERSENS_CLUSTER = {"HYPERSENSITIVITY", "ANAPHYLACTIC REACTION", "DRUG HYPERSENSITIVITY", "INJECTION SITE REACTION", "INJECTION SITE ERYTHEMA", "INJECTION SITE PAIN", "INJECTION SITE SWELLING", "INJECTION SITE PRURITUS", "URTICARIA", "ANGIOEDEMA"}
# Non-infectious ocular surface inflammation (Conjunctivitis) is intentionally excluded
# from INFECTION_CLUSTER because Type 2 biologic conjunctivitis is predominantly non-infectious.
INFECTION_CLUSTER = {
    "SEPSIS", "SEPTIC SHOCK", "PNEUMONIA", "PNEUMONIA BACTERIAL", "BACTERAEMIA", "CELLULITIS",
    "STAPHYLOCOCCAL INFECTION", "URINARY TRACT INFECTION", "HERPES ZOSTER", "INFECTION",
    "OPPORTUNISTIC INFECTION", "SKIN INFECTION", "SUBCUTANEOUS ABSCESS", "NASOPHARYNGITIS",
    "UPPER RESPIRATORY TRACT INFECTION", "BRONCHITIS", "SINUSITIS",
}

ENDPOINTS: list[tuple[str, str, tuple[str, set[str]]]] = [
    ("Pemphigoid (PT)", "pure_meddra_pt", ("pt_set", PEMPHIGOID_PT)),
    ("Bullous pemphigoid cluster", "composite_cluster", ("pt_set", PEMPHIGOID_CLUSTER)),
    ("Psoriasis (PT)", "pure_meddra_pt", ("pt_set", PSORIASIS_PT)),
    ("Psoriasiform cluster", "composite_cluster", ("pt_set", PSORIASIS_CLUSTER)),
    ("Asthma (PT)", "pure_meddra_pt", ("pt_set", ASTHMA_PT)),
    ("Asthma / bronchospasm cluster", "composite_cluster", ("pt_set", ASTHMA_CLUSTER)),
    ("Oedema peripheral (PT)", "pure_meddra_pt", ("pt_set", EDEMA_PT)),
    ("Oedema cluster", "composite_cluster", ("pt_set", EDEMA_CLUSTER)),
    ("Dermatitis atopic (PT)", "pure_meddra_pt", ("pt_set", FLARE_PT)),
    ("Atopic dermatitis / eczema cluster", "composite_cluster", ("pt_set", FLARE_CLUSTER)),
    ("Conjunctivitis (PT)", "pure_meddra_pt", ("pt_set", CONJUNCTIVITIS_PT)),
    ("Dry eye (PT)", "pure_meddra_pt", ("pt_set", DRY_EYE_PT)),
    ("Keratitis (PT)", "pure_meddra_pt", ("pt_set", KERATITIS_PT)),
    ("Ocular surface cluster", "composite_cluster", ("pt_set", OCULAR_CLUSTER)),
    ("Erythema (PT)", "pure_meddra_pt", ("pt_set", ERYTHEMA_PT)),
    ("Facial / head-neck erythema cluster", "composite_cluster", ("pt_set", ERYTHEMA_CLUSTER)),
    ("Arthralgia (PT)", "pure_meddra_pt", ("pt_set", ARTHRALGIA_PT)),
    ("Arthralgia / enthesitis cluster", "composite_cluster", ("pt_set", ARTHRALGIA_CLUSTER)),
    ("Eczema herpeticum (PT)", "pure_meddra_pt", ("pt_set", HERPES_PT)),
    ("Herpes cluster", "composite_cluster", ("pt_set", HERPES_CLUSTER)),
    ("Hypersensitivity (PT)", "pure_meddra_pt", ("pt_set", HYPERSENS_PT)),
    ("Hypersensitivity / injection-site cluster", "composite_cluster", ("pt_set", HYPERSENS_CLUSTER)),
    ("Serious infection (serious=1 + cluster)", "composite_cluster_serious", ("serious_cluster", INFECTION_CLUSTER)),
    ("All-cause fatal outcome (seriousnessdeath=1)", "regulatory_outcome_flag", ("death_flag", set())),
]

TOPICAL_KEYWORDS = ("FOAM", "CREAM", "SHAMPOO", "GEL", "OINTMENT", "LOTION", "TOPICAL", "CUTANEOUS", "SPRAY", "WASH")
ORAL_KEYWORDS = ("TABLET", "CAPSULE", "ORAL", "PILL")

PN_INDICATIONS = {"NEURODERMATITIS", "PRURIGO", "PRURIGO NODULARIS", "NODULAR PRURIGO"}
AD_INDICATIONS = {"ATOPIC DERMATITIS", "DERMATITIS ATOPIC", "ATOPIC ECZEMA", "ECZEMA ATOPIC"}

EXACT_PN_TERMS = ["Neurodermatitis", "Prurigo", "Prurigo nodularis", "Nodular prurigo"]
EXACT_AD_TERMS = ["Atopic dermatitis", "Dermatitis atopic", "Atopic eczema", "Eczema atopic"]


def _api_key_suffix() -> str:
    key = os.environ.get("OPENFDA_API_KEY", "").strip()
    if not key:
        return ""
    return "&api_key=" + urllib.parse.quote(key)


def _validate_openfda_payload(payload: Any, url: str, require_meta_results: bool = True) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise RuntimeError(f"OpenFDA returned non-dict payload ({type(payload).__name__}) for {url}")
    if "error" in payload:
        raise RuntimeError(f"OpenFDA payload contains error object for {url}: {payload['error']}")
    if require_meta_results and "count=" not in url:
        meta = payload.get("meta")
        if not isinstance(meta, dict):
            raise RuntimeError(f"OpenFDA payload missing dict 'meta' for {url}")
        meta_results = meta.get("results")
        if not isinstance(meta_results, dict):
            raise RuntimeError(f"OpenFDA payload missing dict 'meta.results' for {url}")
        total = meta_results.get("total")
        if isinstance(total, bool) or not isinstance(total, int) or total < 0:
            raise RuntimeError(f"OpenFDA payload has invalid meta.results.total ({total!r}, type={type(total).__name__}) for {url}")
    results = payload.get("results")
    if not isinstance(results, list):
        raise RuntimeError(f"OpenFDA payload missing list 'results' ({type(results).__name__}) for {url}")
    if require_meta_results and "count=" not in url:
        total_val = payload["meta"]["results"]["total"]
        if total_val == 0 and len(results) > 0:
            raise RuntimeError(f"OpenFDA inconsistent payload: meta.results.total=0 with {len(results)} non-empty results for {url}")
    return payload


def _urlopen_portable(req: urllib.request.Request, timeout: int) -> Any:
    if _SSL_CTX is not None:
        return urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX)
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_json(
    url: str,
    cache_dir: Path | None = None,
    retries: int = 5,
    timeout: int = 45,
    min_sleep_s: float = 0.28,
    require_meta_results: bool = True,
) -> dict[str, Any]:
    """HTTP 404 plus NOT_FOUND/'No matches found' becomes a zero. Other failures raise."""
    cfile: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cfile = cache_dir / f"req_{hashlib.sha256(url.encode('utf-8')).hexdigest()[:24]}.json"
        if cfile.exists():
            cached = json.loads(cfile.read_text(encoding="utf-8"))
            return _validate_openfda_payload(cached, url, require_meta_results=require_meta_results)
    if os.environ.get("USE_SHARED_BIO_CACHE") == "1":
        try:
            import bio_api_cache  # optional fleet cache; absent on a standalone checkout
        except ImportError:
            bio_api_cache = None
        if bio_api_cache is not None:
            payload = bio_api_cache.fetch_openfda_json(url, retries=max(retries, 6), timeout=timeout)
            validated = _validate_openfda_payload(payload, url, require_meta_results=require_meta_results)
            if cfile is not None:
                cfile.write_text(json.dumps(validated), encoding="utf-8")
            return validated
    keyed = url + _api_key_suffix()
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        if attempt > 0:
            time.sleep(min(2.5 * (2 ** (attempt - 1)), 25.0))
        elif min_sleep_s > 0:
            time.sleep(min_sleep_s)
        req = urllib.request.Request(keyed, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
        try:
            with _urlopen_portable(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
                if raw_bytes[:2] == b"\x1f\x8b":
                    raw_bytes = gzip.decompress(raw_bytes)
                payload = json.loads(raw_bytes.decode("utf-8"))
            validated = _validate_openfda_payload(payload, url, require_meta_results=require_meta_results)
            if cfile is not None:
                cfile.write_text(json.dumps(validated), encoding="utf-8")
            return validated
        except urllib.error.HTTPError as exc:
            raw_err = exc.read() if getattr(exc, "fp", None) is not None else b""
            if raw_err[:2] == b"\x1f\x8b":
                raw_err = gzip.decompress(raw_err)
            raw = raw_err.decode("utf-8", errors="replace")
            if exc.code == 404:
                try:
                    parsed = json.loads(raw)
                except Exception as parse_exc:
                    raise RuntimeError(f"OpenFDA HTTP 404 unparseable JSON for {url}: {raw[:200]}") from parse_exc
                if not isinstance(parsed, dict) or not isinstance(parsed.get("error"), dict):
                    raise RuntimeError(f"OpenFDA HTTP 404 malformed error object for {url}: {raw[:200]}")
                err_code = str(parsed["error"].get("code", "")).upper()
                err_msg = str(parsed["error"].get("message", ""))
                if err_code == "NOT_FOUND" and "no matches found" in err_msg.lower():
                    empty: dict[str, Any] = {"meta": {"results": {"total": 0}}, "results": [], "_openfda_not_found": True}
                    if cfile is not None:
                        cfile.write_text(json.dumps(empty), encoding="utf-8")
                    return empty
                raise RuntimeError(f"OpenFDA HTTP 404 ({err_code}): {err_msg} [{url}]") from exc
            if exc.code in {429, 500, 502, 503, 504} and attempt < retries:
                last_err = exc
                if exc.code == 429:
                    time.sleep(min(30.0 * (attempt + 1), 120.0))
                continue
            raise RuntimeError(f"OpenFDA HTTP {exc.code} for {url}: {raw[:200]}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            if attempt < retries:
                last_err = exc
                continue
            raise RuntimeError(f"OpenFDA request failed after {retries + 1} attempts for {url}: {exc}") from exc
    raise RuntimeError(f"OpenFDA exhausted retries for {url}: {last_err}")


def fetch_all_records(
    base_url: str,
    cache_file: Path | None = None,
    page_size: int = 100,
    max_records: int = 25000,
    retries: int = 5,
    timeout: int = 45,
    min_sleep_s: float = 0.2,
    record_projector: Any | None = None,
) -> list[dict[str, Any]]:
    if cache_file is not None and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and isinstance(cached.get("records"), list):
            exp = cached.get("expected_total")
            if not isinstance(exp, bool) and isinstance(exp, int) and exp >= 0 and exp == len(cached["records"]):
                c_recs = cached["records"]
                c_sids = [str(r.get("safetyreportid", "")).strip() for r in c_recs if isinstance(r, dict) and str(r.get("safetyreportid", "")).strip()]
                if len(c_sids) == len(set(c_sids)):
                    return c_recs
    sep = "&" if "?" in base_url else "?"
    first_url = f"{base_url}{sep}limit={page_size}&skip=0"
    first_page = fetch_json(first_url, cache_dir=None, retries=retries, timeout=timeout, min_sleep_s=min_sleep_s)
    total = int(first_page["meta"]["results"]["total"])
    if total == 0:
        if first_page["results"]:
            raise RuntimeError(f"OpenFDA inconsistent payload: meta.results.total=0 with non-empty results for {base_url}")
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps({"expected_total": 0, "records": []}), encoding="utf-8")
        return []
    if total > max_records:
        raise RuntimeError(f"OpenFDA total={total} exceeds max_records={max_records} for {base_url}")
    proj = record_projector if record_projector is not None else (lambda r: r)
    seen: set[str] = set()
    records: list[dict[str, Any]] = []

    def _take(batch: list[Any], where: str) -> None:
        for raw_r in batch:
            sid = str(raw_r.get("safetyreportid", "")).strip() if isinstance(raw_r, dict) else ""
            if sid:
                if sid in seen:
                    raise RuntimeError(f"OpenFDA pagination returned duplicate safetyreportid {sid!r} {where} for {base_url}")
                seen.add(sid)
            records.append(proj(raw_r))

    _take(first_page["results"], "on page 1")
    skip = len(records)
    while skip < total:
        page = fetch_json(f"{base_url}{sep}limit={page_size}&skip={skip}", cache_dir=None, retries=retries, timeout=timeout, min_sleep_s=min_sleep_s)
        page_total = int(page["meta"]["results"]["total"])
        if page_total != total:
            raise RuntimeError(f"OpenFDA meta.results.total changed mid-pagination ({total} -> {page_total}) at skip={skip} for {base_url}")
        batch = page["results"]
        if not batch:
            raise RuntimeError(f"OpenFDA pagination truncated: received {len(records)} of expected {total} records for {base_url}")
        _take(batch, f"at skip={skip}")
        skip = len(records)
    if len(records) != total:
        raise RuntimeError(f"OpenFDA pagination count mismatch: received {len(records)} vs meta.results.total={total} for {base_url}")
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"expected_total": total, "records": records}), encoding="utf-8")
    return records


def safe_fisher_2x2(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    for v in (a, b, c, d):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 0:
            raise ValueError(f"Invalid 2x2 cell count: {v!r}")
    a, b, c, d = int(a), int(b), int(c), int(d)
    n1, n2 = a + b, c + d
    p1 = (a / n1) if n1 else float("nan")
    p2 = (c / n2) if n2 else float("nan")
    if n1 == 0 or n2 == 0:
        return {"p1": p1, "p2": p2, "proportion_ratio": float("nan"), "or_raw": float("nan"), "or_reported": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan"), "or_method": "undefined_zero_margin", "fisher_p": float("nan")}
    _, fisher_p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    if a == 0 and c == 0:
        pr = float("nan")
    elif a == 0 and c > 0:
        pr = 0.0
    elif c == 0 and a > 0:
        pr = float("inf")
    else:
        pr = p1 / p2
    if (a == 0 and c == 0) or (b == 0 and d == 0):
        return {"p1": p1, "p2": p2, "proportion_ratio": pr, "or_raw": float("nan"), "or_reported": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan"), "or_method": "undefined_zero_margin", "fisher_p": float(fisher_p)}
    if a > 0 and b > 0 and c > 0 and d > 0:
        or_val = (a * d) / (b * c)
        se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        lo = math.exp(math.log(or_val) - 1.959963984540054 * se)
        hi = math.exp(math.log(or_val) + 1.959963984540054 * se)
        return {"p1": p1, "p2": p2, "proportion_ratio": pr, "or_raw": or_val, "or_reported": or_val, "ci95_low": lo, "ci95_high": hi, "or_method": "sample_or_log_wald_ci_exact_fisher_p", "fisher_p": float(fisher_p)}
    exact_res = stats.contingency.odds_ratio([[a, b], [c, d]], kind="conditional")
    exact_ci = exact_res.confidence_interval(confidence_level=0.95)
    lo_ex = float(exact_ci.low)
    hi_ex = float(exact_ci.high)
    if a == 0 and c > 0:
        return {"p1": p1, "p2": p2, "proportion_ratio": pr, "or_raw": 0.0, "or_reported": 0.0, "ci95_low": lo_ex, "ci95_high": hi_ex, "or_method": "exact_conditional_zero_exposed", "fisher_p": float(fisher_p)}
    if c == 0 and a > 0:
        return {"p1": p1, "p2": p2, "proportion_ratio": pr, "or_raw": float("inf"), "or_reported": float("inf"), "ci95_low": lo_ex, "ci95_high": hi_ex, "or_method": "exact_conditional_zero_comparator", "fisher_p": float(fisher_p)}
    return {"p1": p1, "p2": p2, "proportion_ratio": pr, "or_raw": float(exact_res.statistic), "or_reported": float(exact_res.statistic), "ci95_low": lo_ex, "ci95_high": hi_ex, "or_method": "exact_conditional_zero_cell", "fisher_p": float(fisher_p)}


def _openfda_event_url(search_expr: str) -> str:
    return "https://api.fda.gov/drug/event.json?search=" + urllib.parse.quote(search_expr, safe="")


def _openfda_count(search_expr: str) -> int:
    url = _openfda_event_url(search_expr) + "&limit=1"
    res = fetch_json(url, cache_dir=CACHE_DIR)
    return int(res["meta"]["results"]["total"])


def build_index_drug_expr(drug_key: str) -> str:
    dk = drug_key.upper().strip()
    tokens = DRUG_MATCH_TOKENS[dk]
    terms = [f'patient.drug.openfda.generic_name:"{dk}"']
    for tk in tokens:
        terms.append(f'patient.drug.openfda.generic_name:"{tk}"')
        terms.append(f'patient.drug.medicinalproduct:"{tk}"')
    # Preserve order while dropping duplicates from the key also being an alias.
    seen: list[str] = []
    for t in terms:
        if t not in seen:
            seen.append(t)
    return "(" + " OR ".join(seen) + ")"


DRUG_QUERIES = {dk: build_index_drug_expr(dk) for dk in DRUG_MATCH_TOKENS}


def build_query_cache_path(prefix: str, query_str: str, cache_dir: Path = CACHE_DIR) -> Path:
    digest = hashlib.sha256(f"{CACHE_SCHEMA_VERSION}|{query_str}".encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{prefix}_{CACHE_SCHEMA_VERSION}_{digest}.json"


def build_ddi_codrug_expr(codrug_generics: list[str]) -> str:
    terms: list[str] = []
    for g in codrug_generics:
        gu = g.upper().strip()
        terms.append(f'patient.drug.openfda.generic_name:"{gu}"')
        terms.append(f'patient.drug.medicinalproduct:"{gu}"')
        if gu == "KETOCONAZOLE":
            terms.append('patient.drug.medicinalproduct:"NIZORAL"')
    return "(" + " OR ".join(terms) + ")"


def _ind_exact_query(exact_terms: list[str], extra_clauses: list[str] | None = None) -> str:
    parts = [f'patient.drug.drugindication.exact:"{t}"' for t in exact_terms]
    if extra_clauses:
        parts.extend(extra_clauses)
    return "(" + " OR ".join(parts) + ")"


def _norm_ind(s: Any) -> str:
    return " ".join(str(s or "").upper().replace("\u2019", "'").split())


def _drug_entry_matches(d: dict[str, Any], drug_key: str) -> bool:
    tokens = DRUG_MATCH_TOKENS[drug_key]
    glist = [str(g).upper() for g in ((d.get("openfda") or {}).get("generic_name") or [])]
    mp = str(d.get("medicinalproduct") or "").upper()
    return any(any(tk in g for g in glist) or tk in mp for tk in tokens)


def _record_matches_drug(rec: dict[str, Any], drug_key: str) -> bool:
    return any(_drug_entry_matches(d, drug_key) for d in ((rec.get("patient") or {}).get("drug") or []))


def _record_matches_indication(rec: dict[str, Any], drug_key: str, ind_set: set[str], tier: str) -> bool:
    drugs = (rec.get("patient") or {}).get("drug") or []
    if tier == "report_level_indication":
        return any(_norm_ind(d.get("drugindication")) in ind_set for d in drugs)
    if tier == "drug_entry_indication":
        return any(_drug_entry_matches(d, drug_key) and _norm_ind(d.get("drugindication")) in ind_set for d in drugs)
    if tier == "drug_entry_suspect_char1":
        return any(
            _drug_entry_matches(d, drug_key) and str(d.get("drugcharacterization", "")).strip() == "1" and _norm_ind(d.get("drugindication")) in ind_set
            for d in drugs
        )
    raise ValueError(f"Unknown tier: {tier}")


def _record_matches_endpoint(rec: dict[str, Any], mode: str, pt_set: set[str]) -> bool:
    if mode == "death_flag":
        return str(rec.get("seriousnessdeath", "")).strip() == "1"
    pts = {str(rx.get("reactionmeddrapt", "")).upper().strip() for rx in ((rec.get("patient") or {}).get("reaction") or []) if rx.get("reactionmeddrapt")}
    if mode == "pt_set":
        return bool(pts & pt_set)
    if mode == "serious_cluster":
        return str(rec.get("serious", "")).strip() == "1" and bool(pts & pt_set)
    raise ValueError(f"Unknown endpoint mode: {mode}")


def _slim_record(r: dict[str, Any]) -> dict[str, Any]:
    pat = r.get("patient") or {}
    drugs = []
    for d in pat.get("drug") or []:
        of = d.get("openfda") or {}
        drugs.append(
            {
                "medicinalproduct": d.get("medicinalproduct", ""),
                "drugcharacterization": str(d.get("drugcharacterization", "")),
                "drugindication": d.get("drugindication", ""),
                "drugdosageform": d.get("drugdosageform", ""),
                "drugadministrationroute": d.get("drugadministrationroute", ""),
                "drugstartdate": d.get("drugstartdate", ""),
                "drugenddate": d.get("drugenddate", ""),
                "openfda": {"generic_name": of.get("generic_name") or []},
            }
        )
    return {
        "safetyreportid": str(r.get("safetyreportid", "")),
        "receivedate": str(r.get("receivedate", "")),
        "serious": str(r.get("serious", "")),
        "seriousnessdeath": str(r.get("seriousnessdeath", "")),
        "occurcountry": str(r.get("occurcountry", "")),
        "primarysourcecountry": str(r.get("primarysourcecountry", "")),
        "occp_cod": str(r.get("occp_cod") or ((r.get("primarysource") or {}).get("qualification") or "")),
        "patient": {
            "patientonsetage": str(pat.get("patientonsetage", "")),
            "patientonsetageunit": str(pat.get("patientonsetageunit", "")),
            "patientsex": str(pat.get("patientsex", "")),
            "reaction": [{"reactionmeddrapt": rx.get("reactionmeddrapt", "")} for rx in (pat.get("reaction") or [])],
            "drug": drugs,
        },
    }


def _age_in_years(rec: dict[str, Any]) -> float | None:
    pat = rec.get("patient") or {}
    raw_age = str(pat.get("patientonsetage") or "").strip()
    if not raw_age:
        return None
    try:
        val = float(raw_age)
    except ValueError:
        return None
    unit = str(pat.get("patientonsetageunit") or "").upper().strip()
    if unit in {"801", "YR", "YEAR", "YEARS"}:
        yr = val
    elif unit in {"800", "DEC", "DECADE"}:
        yr = val * 10.0
    elif unit in {"802", "MON", "MONTH", "MONTHS"}:
        yr = val / 12.0
    elif unit in {"803", "WK", "WEEK", "WEEKS"}:
        yr = val / 52.1775
    elif unit in {"804", "DY", "DAY", "DAYS"}:
        yr = val / 365.25
    elif unit in {"805", "HR", "HOUR", "HOURS"}:
        yr = val / 8766.0
    elif unit == "":
        yr = val
    else:
        return None
    if 0.0 <= yr <= 120.0:
        return yr
    return None


def _count_fda_indications(ind_text: str) -> tuple[int, list[str]]:
    subs = re.findall(r"\b(1\.\d+)\s+([A-Z][A-Za-z0-9\s,\-/()]{2,55}?)(?=\s+(?:DUPIXENT|NEMLUVIO|EBGLYSS|ADBRY)\b|\s+is\s+indicated)", ind_text or "")
    seen: dict[str, str] = {}
    for code, title in subs:
        if code not in seen:
            seen[code] = f"{code} {' '.join(title.split())}"
    if seen:
        return len(seen), list(seen.values())
    if ind_text and ind_text.strip():
        return 1, ["1 Atopic Dermatitis"] if "atopic dermatitis" in ind_text.lower() else ["1 Primary Indication"]
    return 0, []


_project_lean_faers_record = _slim_record


def _record_has_systemic_codrug(rec: dict[str, Any], codrug_generics: list[str]) -> tuple[bool, bool]:
    drugs = (rec.get("patient") or {}).get("drug") or []
    has_systemic = False
    saw_keto_non_oral = False
    targets = [g.upper() for g in codrug_generics]
    for d in drugs:
        glist = [str(g).upper() for g in ((d.get("openfda") or {}).get("generic_name") or [])]
        mp = str(d.get("medicinalproduct") or "").upper()
        form = str(d.get("drugdosageform") or "").upper()
        route = str(d.get("drugadministrationroute") or "").strip()
        for tg in targets:
            matched = any(tg in g for g in glist) or (tg in mp) or (tg == "KETOCONAZOLE" and "NIZORAL" in mp)
            if not matched:
                continue
            if tg == "KETOCONAZOLE":
                is_topical = any(k in form for k in TOPICAL_KEYWORDS) or any(k in mp for k in TOPICAL_KEYWORDS) or route in {"061", "065"}
                is_oral = any(k in form for k in ORAL_KEYWORDS) or route == "048"
                if is_oral and not is_topical:
                    has_systemic = True
                else:
                    saw_keto_non_oral = True
            else:
                has_systemic = True
    return has_systemic, (not has_systemic and saw_keto_non_oral)


def _deduplicate_patient_clusters(records: list[dict[str, Any]], event_pts_set: set[str], event_mode: str = "pt_set") -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n_clusters": 0, "a_clusters": 0, "n_collapsed": 0, "max_cluster_size": 0, "top_cluster_country": ""}
    meta = []
    for r in records:
        pat = r.get("patient") or {}
        country = str(r.get("occurcountry") or r.get("primarysourcecountry") or "").upper().strip()
        age = str(pat.get("patientonsetage", "")).strip()
        ageunit = str(pat.get("patientonsetageunit", "")).strip()
        sex = str(pat.get("patientsex", "")).strip()
        pts = {str(rx.get("reactionmeddrapt", "")).upper().strip() for rx in (pat.get("reaction") or []) if rx.get("reactionmeddrapt")}
        ev = _record_matches_endpoint(r, event_mode, event_pts_set)
        meta.append((country, age, ageunit, sex, pts, ev))
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    by_country: dict[str, list[int]] = {}
    for i, (c, _, _, _, _, _) in enumerate(meta):
        if c:
            by_country.setdefault(c, []).append(i)
    for idxs in by_country.values():
        for ii, i in enumerate(idxs):
            ci, ai, aui, si, pi, _ = meta[i]
            if not pi:
                continue
            for j in idxs[ii + 1 :]:
                _, aj, auj, sj, pj, _ = meta[j]
                if not pj:
                    continue
                inter = len(pi & pj)
                if inter == 0:
                    continue
                jacc = inter / len(pi | pj)
                same_demo = bool(ai and aj and si and sj and ai == aj and aui == auj and si == sj)
                if (same_demo and (jacc >= 0.40 or inter >= 5)) or (jacc >= 0.70 and len(pi) >= 3 and len(pj) >= 3):
                    union(i, j)
    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    a_clusters = sum(1 for members in clusters.values() if any(meta[idx][5] for idx in members))
    top_root = max(clusters, key=lambda k: len(clusters[k]))
    return {
        "n_clusters": len(clusters),
        "a_clusters": a_clusters,
        "n_collapsed": n - len(clusters),
        "max_cluster_size": len(clusters[top_root]),
        "top_cluster_country": meta[clusters[top_root][0]][0],
    }


def _run_pairwise_endpoints(comparison_id: str, stratum: str, drug_a: str, drug_b: str, recs_a: list[dict[str, Any]], recs_b: list[dict[str, Any]], tier: str, window: str) -> list[dict[str, Any]]:
    overlap = {r["safetyreportid"] for r in recs_a} & {r["safetyreportid"] for r in recs_b}
    if overlap:
        raise RuntimeError(f"Non-disjoint cohort detected in {comparison_id} ({tier}): {len(overlap)} shared IDs")
    out = []
    na, nb = len(recs_a), len(recs_b)
    for ep_name, ep_type, (mode, pts) in ENDPOINTS:
        a_ev = sum(1 for r in recs_a if _record_matches_endpoint(r, mode, pts))
        c_ev = sum(1 for r in recs_b if _record_matches_endpoint(r, mode, pts))
        res = safe_fisher_2x2(a_ev, na - a_ev, c_ev, nb - c_ev)
        out.append(
            {
                "comparison_id": comparison_id,
                "stratum": stratum,
                "window": window,
                "drug_a": drug_a,
                "drug_b": drug_b,
                "endpoint": ep_name,
                "endpoint_type": ep_type,
                "attribution_tier": tier,
                "shared_safetyreportids": 0,
                "n_a_events": a_ev,
                "n_a_total": na,
                "pct_a": round(100.0 * res["p1"], 3) if math.isfinite(res["p1"]) else float("nan"),
                "n_b_events": c_ev,
                "n_b_total": nb,
                "pct_b": round(100.0 * res["p2"], 3) if math.isfinite(res["p2"]) else float("nan"),
                "proportion_ratio": res["proportion_ratio"] if not math.isfinite(res["proportion_ratio"]) else round(res["proportion_ratio"], 4),
                "or_raw": res["or_raw"] if not math.isfinite(res["or_raw"]) else round(res["or_raw"], 4),
                "or_reported": res["or_reported"] if not math.isfinite(res["or_reported"]) else round(res["or_reported"], 4),
                "ci95_low": res["ci95_low"] if not math.isfinite(res["ci95_low"]) else round(res["ci95_low"], 4),
                "ci95_high": res["ci95_high"] if not math.isfinite(res["ci95_high"]) else round(res["ci95_high"], 4),
                "or_method": res["or_method"],
                "fisher_p": res["fisher_p"],
            }
        )
    return out


def _bh_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["fdr_bh"] = np.nan
    for _, idx in df.groupby(["comparison_id", "attribution_tier"]).groups.items():
        sub = df.loc[list(idx), "fisher_p"]
        ok = sub.index[np.isfinite(sub.to_numpy(dtype=float))]
        if len(ok) == 0:
            continue
        _, q, _, _ = multipletests(df.loc[ok, "fisher_p"].astype(float), method="fdr_bh")
        df.loc[ok, "fdr_bh"] = q
    return df


def _fmt_yyyymmdd(raw: str) -> str:
    raw = str(raw or "")
    return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}" if len(raw) == 8 and raw.isdigit() else raw


def _ap_rows(rec: dict[str, Any]) -> list[dict[str, str]]:
    app_no = str(rec.get("application_number") or "")
    rows = []
    for s in rec.get("submissions") or []:
        if str(s.get("submission_status", "")).upper() != "AP":
            continue
        rows.append(
            {
                "application_number": app_no,
                "submission_type": str(s.get("submission_type") or ""),
                "submission_number": str(s.get("submission_number") or ""),
                "submission_status_date": _fmt_yyyymmdd(str(s.get("submission_status_date") or "")),
                "submission_class_code": str((s.get("submission_class_code") or "") if not isinstance(s.get("submission_class_code"), dict) else ""),
                "review_priority": str(s.get("review_priority") or ""),
            }
        )
    return rows


def _fetch_drugsfda_for_brand(brand: str, label_apps: list[str]) -> tuple[str, list[dict[str, str]]]:
    """Every Drugs@FDA application whose product brand matches, plus label-listed BLAs/NDAs."""
    seen: dict[str, dict[str, Any]] = {}
    brand_url = "https://api.fda.gov/drug/drugsfda.json?search=" + urllib.parse.quote(f'products.brand_name:"{brand}"', safe="") + "&limit=20"
    brand_res = fetch_json(brand_url, cache_dir=CACHE_DIR)
    for rec in brand_res.get("results") or []:
        app_no = str(rec.get("application_number") or "")
        if app_no:
            seen[app_no] = rec
    for app_no in label_apps:
        if app_no in seen:
            continue
        url = "https://api.fda.gov/drug/drugsfda.json?search=" + urllib.parse.quote(f'application_number:"{app_no}"', safe="") + "&limit=1"
        res = fetch_json(url, cache_dir=CACHE_DIR)
        for rec in res.get("results") or []:
            got = str(rec.get("application_number") or app_no)
            seen[got] = rec
    if not seen:
        raise RuntimeError(f"No Drugs@FDA application for {brand}. Label applications: {label_apps}")
    sponsor = ""
    rows: list[dict[str, str]] = []
    for app_no in sorted(seen):
        rec = seen[app_no]
        sponsor = sponsor or str(rec.get("sponsor_name") or "")
        rows.extend(_ap_rows(rec))
    return sponsor, rows


def _join_label_field(rec: dict[str, Any], key: str) -> str:
    val = rec.get(key)
    if isinstance(val, list):
        return " ".join(" ".join(str(x).split()) for x in val)
    return str(val or "")


def _dailymed_sections(set_id: str) -> dict[str, str]:
    cfile = CACHE_DIR / f"dailymed_{set_id}.xml"
    if not cfile.exists():
        time.sleep(0.3)
        req = urllib.request.Request(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{set_id}.xml", headers={"User-Agent": USER_AGENT})
        with _urlopen_portable(req, 50) as resp:
            cfile.write_bytes(resp.read())
    root = ET.fromstring(cfile.read_text(encoding="utf-8", errors="replace"))
    ns = {"hl7": "urn:hl7-org:v3"}
    loinc = {"34066-1": "boxed_warning", "34070-3": "contraindications", "43685-7": "warnings_and_precautions", "34073-7": "drug_interactions", "34067-9": "indications_and_usage"}
    sections: dict[str, str] = {}
    for sec in root.findall(".//hl7:section", ns):
        code_el = sec.find("hl7:code", ns)
        if code_el is None:
            continue
        code = code_el.attrib.get("code", "")
        if code in loinc:
            sections[loinc[code]] = " ".join(" ".join(sec.itertext()).split())
    return sections


def audit_2026_fda_labels() -> pd.DataFrame:
    rows = []
    excerpts: dict[str, Any] = {}
    for spec in BRANDS:
        url = "https://api.fda.gov/drug/label.json?search=" + urllib.parse.quote(f'openfda.brand_name:"{spec["brand"]}"', safe="") + "&limit=20"
        res = fetch_json(url, cache_dir=CACHE_DIR)
        recs = sorted(res.get("results") or [], key=lambda r: str(r.get("effective_time") or ""), reverse=True)
        if not recs:
            raise RuntimeError(f"No OpenFDA label for {spec['brand']}")
        rec = recs[0]
        of = rec.get("openfda") or {}
        apps = [str(a) for a in (of.get("application_number") or [])]
        if not apps:
            raise RuntimeError(f"No application number on {spec['brand']} label")
        sponsor, submissions = _fetch_drugsfda_for_brand(spec["brand"], apps)
        app_nos = sorted({s["application_number"] for s in submissions if s["application_number"]})
        app_no = ";".join(app_nos)
        orig_by_app = []
        for one_app in app_nos:
            origs = sorted(
                s["submission_status_date"]
                for s in submissions
                if s["application_number"] == one_app and s["submission_type"].upper() == "ORIG" and s["submission_status_date"]
            )
            if origs:
                orig_by_app.append(f"{one_app}:{origs[0]}")
        orig = orig_by_app[0].split(":", 1)[1] if orig_by_app else ""
        # Earliest original action across applications, not the first BLA number.
        if orig_by_app:
            orig = sorted(piece.split(":", 1)[1] for piece in orig_by_app)[0]
        ap_dates = sorted({s["submission_status_date"] for s in submissions if s["submission_status_date"]})
        missing = [d for d in EXPECTED_APPROVAL_DATES[spec["brand"]] if d not in ap_dates]
        if missing:
            raise RuntimeError(f"{spec['brand']} {app_no} missing expected approval dates {missing}. Live dates: {ap_dates[:40]}")
        recent = [s for s in submissions if s["submission_status_date"] >= "2025-01-01"]
        ind = _join_label_field(rec, "indications_and_usage")
        wp = " ".join(filter(None, [_join_label_field(rec, "warnings_and_cautions"), _join_label_field(rec, "warnings"), _join_label_field(rec, "warnings_and_precautions")]))
        ddi = " ".join(filter(None, [_join_label_field(rec, "drug_interactions"), _join_label_field(rec, "drug_interactions_table")]))
        bw = _join_label_field(rec, "boxed_warning")
        ci = _join_label_field(rec, "contraindications")
        set_id = str(rec.get("set_id") or "")
        source = "OpenFDA drug/label.json"
        if len(wp) < 200 or len(ddi) < 80:
            dm = _dailymed_sections(set_id)
            wp = wp if len(wp) >= len(dm.get("warnings_and_precautions", "")) else dm.get("warnings_and_precautions", wp)
            ddi = ddi if len(ddi) >= len(dm.get("drug_interactions", "")) else dm.get("drug_interactions", ddi)
            ind = ind or dm.get("indications_and_usage", "")
            bw = bw or dm.get("boxed_warning", "")
            source = "OpenFDA drug/label.json + DailyMed SPL XML v2"
        blob = " ".join([ind, wp, ddi, ci])
        n_ind, ind_titles = _count_fda_indications(ind)
        row = {
            "brand": spec["brand"],
            "generic": spec["generic"],
            "application_number": app_no,
            "sponsor": sponsor,
            "original_fda_approval_date": orig,
            "original_approval_by_application": ";".join(orig_by_app),
            "expected_dates_present": ";".join(EXPECTED_APPROVAL_DATES[spec["brand"]]),
            "approval_dates_2025_2026": ";".join(
                s["application_number"] + ":" + s["submission_status_date"] + ":" + s["submission_type"] + s["submission_number"] for s in recent
            ),
            "n_approval_submissions": len(submissions),
            "n_fda_indications": n_ind,
            "indication_sections": "; ".join(ind_titles),
            "label_effective_date": _fmt_yyyymmdd(str(rec.get("effective_time") or "")),
            "spl_set_id": set_id,
            "source": source,
            "indications_chars": len(ind),
            "warnings_chars": len(wp),
            "drug_interactions_chars": len(ddi),
            "has_boxed_warning": bool(bw.strip()),
            "label_mentions_prurigo_nodularis": "prurigo" in ind.lower(),
            "label_mentions_atopic_dermatitis": "atopic dermatitis" in ind.lower(),
            "label_mentions_bullous_pemphigoid": "pemphigoid" in ind.lower(),
            "label_mentions_csu": "urticaria" in ind.lower(),
            "label_mentions_copd": bool(re.search(r"chronic obstructive|COPD", ind, re.I)),
            "sec5_hypersensitivity": bool(LABEL_HYPERSENS_RE.search(wp)),
            "sec5_conjunctivitis_or_keratitis": bool(LABEL_CONJUNCTIVITIS_RE.search(wp)),
            "sec5_eosinophilic": bool(LABEL_EOSINOPHIL_RE.search(wp)),
            "sec5_psoriasis": bool(LABEL_PSORIASIS_RE.search(wp)),
            "sec5_arthralgia": bool(LABEL_ARTHRALGIA_RE.search(wp)),
            "sec5_parasitic": bool(LABEL_PARASITE_RE.search(wp)),
            "sec5_live_vaccines": bool(LABEL_LIVE_VACCINE_RE.search(blob)),
            "sec5_asthma": bool(LABEL_ASTHMA_RE.search(wp)),
            "sec5_corticosteroid_reduction": bool(LABEL_STEROID_REDUCTION_RE.search(wp)),
            "sec5_dermatitis_flare_language": bool(LABEL_FLARE_RE.search(wp)),
            "sec5_pemphigoid_language": bool(LABEL_PEMPHIGOID_RE.search(blob)),
            "sec7_cyp450": bool(LABEL_CYP450_RE.search(ddi)),
            "sec7_live_vaccines": bool(LABEL_LIVE_VACCINE_RE.search(ddi) or LABEL_LIVE_VACCINE_RE.search(wp)),
        }
        rows.append(row)
        excerpts[spec["brand"]] = {
            "application_number": app_no,
            "sponsor": sponsor,
            "original_fda_approval_date": orig,
            "original_approval_by_application": row["original_approval_by_application"],
            "approval_dates_2025_2026": row["approval_dates_2025_2026"],
            "indications_and_usage_full": ind,
            "warnings_precautions_full": wp,
            "drug_interactions_full": ddi,
            "boxed_warning_full": bw,
            "contraindications_full": ci,
        }
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "fda_2026_labels_audit.csv", index=False)
    df.to_csv(RESULTS_DIR / "fda_label_warnings.csv", index=False)
    (RESULTS_DIR / "fda_2026_label_excerpts.json").write_text(json.dumps(excerpts), encoding="utf-8")
    return df


def _discover_indication_terms(drug_key: str, start: str, end: str, keywords: tuple[str, ...]) -> list[str]:
    q = f"({DRUG_QUERIES[drug_key]}) AND receivedate:[{start} TO {end}]"
    url = _openfda_event_url(q) + "&count=patient.drug.drugindication.exact&limit=1000"
    try:
        payload = fetch_json(url, cache_dir=CACHE_DIR, require_meta_results=False)
    except RuntimeError as exc:
        if "NOT_FOUND" in str(exc) or "No matches" in str(exc):
            return []
        raise
    found = []
    for row in payload.get("results") or []:
        term = str(row.get("term") or "").strip()
        low = term.lower()
        if keywords == PN_KEYWORDS and any(x in low for x in PN_TERM_EXCLUSIONS):
            continue
        if any(k in low for k in keywords):
            found.append(term)
    # Stable unique order.
    out = []
    for t in found:
        if t not in out:
            out.append(t)
    return out


def _parse_date(s: str) -> dt.date | None:
    s = str(s or "")
    if len(s) == 8 and s.isdigit():
        try:
            return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        except ValueError:
            return None
    return None


def _shift(day: dt.date, n: int) -> str:
    return (day + dt.timedelta(days=n)).strftime("%Y%m%d")


def _fetch_bisect(drug_key: str, indication_q: str, start: str, end: str, tag: str) -> list[dict[str, Any]]:
    q = f"({DRUG_QUERIES[drug_key]}) AND {indication_q} AND receivedate:[{start} TO {end}]"
    n = _openfda_count(q)
    print(f"  {tag} {drug_key} {start}-{end} n={n}", flush=True)
    if n == 0:
        return []
    if n <= 9000:
        url = _openfda_event_url(q)
        cfile = build_query_cache_path(f"{tag}_{drug_key}_{start}_{end}", q)
        return fetch_all_records(url, cache_file=cfile, page_size=100, record_projector=_slim_record)
    start_d, end_d = _parse_date(start), _parse_date(end)
    if start_d is None or end_d is None or (end_d - start_d).days < 1:
        raise RuntimeError(f"Cannot bisect {drug_key} {start}-{end} with n={n}")
    mid = start_d + (end_d - start_d) / 2
    mid_s = mid.strftime("%Y%m%d")
    if mid_s <= start or mid_s >= end:
        mid_s = _shift(start_d, 1) if _shift(start_d, 1) < end else start
    right_start = _shift(_parse_date(mid_s), 1)  # type: ignore[arg-type]
    left = _fetch_bisect(drug_key, indication_q, start, mid_s, tag)
    right = _fetch_bisect(drug_key, indication_q, right_start, end, tag)
    sids = [r["safetyreportid"] for r in left + right]
    if len(sids) != len(set(sids)):
        raise RuntimeError(f"Date bisection duplicated safetyreportids for {drug_key}")
    return left + right


def _duration(records: list[dict[str, Any]], drug_key: str) -> dict[str, Any]:
    vals = []
    for r in records:
        recv = _parse_date(str(r.get("receivedate") or ""))
        best = None
        for d in (r.get("patient") or {}).get("drug") or []:
            if not _drug_entry_matches(d, drug_key):
                continue
            sd = _parse_date(str(d.get("drugstartdate") or ""))
            if sd is None:
                continue
            ed = _parse_date(str(d.get("drugenddate") or "")) or recv
            if ed is None:
                continue
            delta = (ed - sd).days
            if 0 <= delta <= 3650:
                best = delta if best is None else min(best, delta)
        if best is not None:
            vals.append(best)
    if not vals:
        return {"n_with_dates": 0, "n_total": len(records), "median_start_to_stop_or_receipt_days": float("nan"), "iqr_low": float("nan"), "iqr_high": float("nan")}
    arr = np.array(vals, dtype=float)
    return {
        "n_with_dates": len(vals),
        "n_total": len(records),
        "median_start_to_stop_or_receipt_days": round(float(np.median(arr)), 1),
        "iqr_low": round(float(np.percentile(arr, 25)), 1),
        "iqr_high": round(float(np.percentile(arr, 75)), 1),
    }


def _drop_overlap(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    shared = {r["safetyreportid"] for r in a} & {r["safetyreportid"] for r in b}
    if not shared:
        return a, b, 0
    return [r for r in a if r["safetyreportid"] not in shared], [r for r in b if r["safetyreportid"] not in shared], len(shared)


def _year_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in records:
        y = str(r.get("receivedate") or "")[:4]
        if y:
            out[y] = out.get(y, 0) + 1
    return out


def run_faers(snapshot: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Discover the literal indication strings inside the widest post-launch window.
    pn_terms: list[str] = []
    ad_terms: list[str] = []
    for drug in ("DUPILUMAB", "NEMOLIZUMAB", "LEBRIKIZUMAB", "TRALOKINUMAB"):
        for term in _discover_indication_terms(drug, "20240812", SNAPSHOT_END, PN_KEYWORDS):
            if term not in pn_terms:
                pn_terms.append(term)
        for term in _discover_indication_terms(drug, "20240913", SNAPSHOT_END, AD_KEYWORDS):
            if term not in ad_terms:
                ad_terms.append(term)
    if not pn_terms:
        pn_terms = list(EXACT_PN_TERMS)
    if not ad_terms:
        ad_terms = list(EXACT_AD_TERMS)
    pn_q = _ind_exact_query(pn_terms)
    ad_q = _ind_exact_query(ad_terms)
    pn_set = {_norm_ind(t) for t in pn_terms}
    ad_set = {_norm_ind(t) for t in ad_terms}

    cohorts = {
        "PN_20240812": ("PN", "20240812", pn_q, pn_set, ["NEMOLIZUMAB", "DUPILUMAB"]),
        "AD_20241213": ("AD", "20241213", ad_q, ad_set, ["NEMOLIZUMAB", "LEBRIKIZUMAB", "TRALOKINUMAB", "DUPILUMAB"]),
        "AD_20240913": ("AD", "20240913", ad_q, ad_set, ["LEBRIKIZUMAB", "TRALOKINUMAB", "DUPILUMAB"]),
    }
    stored: dict[tuple[str, str], list[dict[str, Any]]] = {}
    align_rows = []
    stratum_rows = []
    for tag, (family, start, iq, ind_set, drugs) in cohorts.items():
        for drug in drugs:
            recs = _fetch_bisect(drug, iq, start, SNAPSHOT_END, tag)
            bad = []
            for r in recs:
                drug_ok = _record_matches_drug(r, drug)
                ind_ok = _record_matches_indication(r, drug, ind_set, "report_level_indication")
                if not (drug_ok and ind_ok):
                    bad.append(r["safetyreportid"])
            if bad:
                raise RuntimeError(f"Query/classifier mismatch for {drug} {tag}: {len(bad)} of {len(recs)} records")
            stored[(tag, drug)] = recs
            years = _year_counts(recs)
            n_aligned_s = len(recs) - len(bad)
            align_frac_s = round(n_aligned_s / len(recs), 6) if recs else float("nan")
            align_rows.append({"cohort": tag, "drug": drug, "n_reports": len(recs), "n_misaligned": len(bad), "alignment_fraction": align_frac_s, "window_start": start, "window_end": SNAPSHOT_END, "indication_terms": " | ".join(sorted(ind_set))})
            stratum_rows.append({"cohort": tag, "family": family, "drug": drug, "n_reports": len(recs), "window_start": start, "window_end": SNAPSHOT_END, "year_counts": json.dumps(years), "snapshot_last_updated": snapshot})

    comparisons = [
        ("PN_nemo_vs_dupi", "PN_20240812", "NEMOLIZUMAB", "DUPILUMAB", "Nemolizumab launch window, literal prurigo indication strings", pn_set),
        ("AD_nemo_vs_leb", "AD_20241213", "NEMOLIZUMAB", "LEBRIKIZUMAB", "Atopic dermatitis, nemolizumab AD window", ad_set),
        ("AD_nemo_vs_tral", "AD_20241213", "NEMOLIZUMAB", "TRALOKINUMAB", "Atopic dermatitis, nemolizumab AD window", ad_set),
        ("AD_nemo_vs_dupi", "AD_20241213", "NEMOLIZUMAB", "DUPILUMAB", "Atopic dermatitis, nemolizumab AD window", ad_set),
        ("AD_leb_vs_tral", "AD_20240913", "LEBRIKIZUMAB", "TRALOKINUMAB", "Atopic dermatitis, lebrikizumab launch window", ad_set),
        ("AD_leb_vs_dupi", "AD_20240913", "LEBRIKIZUMAB", "DUPILUMAB", "Atopic dermatitis, lebrikizumab launch window", ad_set),
    ]
    endpoint_rows = []
    sens_rows = []
    dur_rows = []
    tiers = ["report_level_indication", "drug_entry_indication", "drug_entry_suspect_char1"]
    for cid, tag, a, b, stratum, ind_set in comparisons:
        rec_a, rec_b, n_shared = _drop_overlap(stored[(tag, a)], stored[(tag, b)])
        window = f"{cohorts[tag][1]}-{SNAPSHOT_END}"
        sens_rows.append({"comparison_id": cid, "n_shared_safetyreportids_excluded": n_shared, "n_a_after": len(rec_a), "n_b_after": len(rec_b), "weber_note": "Both products are evaluated inside a post-2024 window; year counts are in the stratum table"})
        for tier in tiers:
            fa = [r for r in rec_a if _record_matches_indication(r, a, ind_set, tier)]
            fb = [r for r in rec_b if _record_matches_indication(r, b, ind_set, tier)]
            endpoint_rows.extend(_run_pairwise_endpoints(cid, stratum, a, b, fa, fb, tier, window))
        for drug, recs in ((a, rec_a), (b, rec_b)):
            dur = _duration(recs, drug)
            dur_rows.append({"comparison_id": cid, "drug": drug, **dur, "duration_definition": "median start-to-stop/receipt duration (n with dates / n reports)"})
    df_ep = _bh_frame(pd.DataFrame(endpoint_rows))
    df_ep.to_csv(RESULTS_DIR / "faers_head_to_head_endpoints.csv", index=False)
    pd.DataFrame(stratum_rows).to_csv(RESULTS_DIR / "faers_stratum_summary.csv", index=False)
    pd.DataFrame(align_rows).to_csv(RESULTS_DIR / "faers_query_alignment.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(RESULTS_DIR / "faers_sensitivity_audit.csv", index=False)
    pd.DataFrame(dur_rows).to_csv(RESULTS_DIR / "faers_duration_summary.csv", index=False)
    (RESULTS_DIR / "faers_indication_terms.json").write_text(json.dumps({"prurigo_nodularis": pn_terms, "atopic_dermatitis": ad_terms, "snapshot_last_updated": snapshot}, indent=2), encoding="utf-8")
    return df_ep, pd.DataFrame(stratum_rows), pd.DataFrame(align_rows)


DDI_SCENARIOS = [
    {"ddi_id": "NEMO_steroid_infection", "index_drug": "NEMOLIZUMAB", "window": ("20240812", "PN"), "codrug_generics": ["PREDNISONE", "PREDNISOLONE", "METHYLPREDNISOLONE"], "codrug_label": "Systemic corticosteroids", "event_label": "Serious infection (serious=1 + cluster)", "event_mode": "serious_cluster", "event_pts": INFECTION_CLUSTER, "label_anchor": "Biologic plus systemic corticosteroid co-reporting, serious-infection cluster", "negative_control": False},
    {"ddi_id": "NEMO_mtx_herpes", "index_drug": "NEMOLIZUMAB", "window": ("20240812", "PN"), "codrug_generics": ["METHOTREXATE"], "codrug_label": "Methotrexate", "event_label": "Herpes cluster", "event_mode": "pt_set", "event_pts": HERPES_CLUSTER, "label_anchor": "Immunosuppressant co-therapy and herpes / eczema herpeticum cluster", "negative_control": False},
    {"ddi_id": "NEMO_csa_infection", "index_drug": "NEMOLIZUMAB", "window": ("20240812", "PN"), "codrug_generics": ["CYCLOSPORINE"], "codrug_label": "Cyclosporine", "event_label": "Serious infection (serious=1 + cluster)", "event_mode": "serious_cluster", "event_pts": INFECTION_CLUSTER, "label_anchor": "Calcineurin-inhibitor co-therapy and serious infection", "negative_control": False},
    {"ddi_id": "NEMO_jak_herpes", "index_drug": "NEMOLIZUMAB", "window": ("20240812", "PN"), "codrug_generics": ["UPADACITINIB", "ABROCITINIB", "BARICITINIB"], "codrug_label": "Oral JAK inhibitors", "event_label": "Herpes cluster", "event_mode": "pt_set", "event_pts": HERPES_CLUSTER, "label_anchor": "JAK-inhibitor co-therapy and herpes cluster", "negative_control": False},
    {"ddi_id": "DUPI_steroid_pemphigoid", "index_drug": "DUPILUMAB", "window": ("20240812", "PN"), "codrug_generics": ["PREDNISONE", "PREDNISOLONE"], "codrug_label": "Systemic corticosteroids", "event_label": "Pemphigoid (PT)", "event_mode": "pt_set", "event_pts": PEMPHIGOID_PT, "label_anchor": "Steroid co-therapy among prurigo reports and pemphigoid PT", "negative_control": False},
    {"ddi_id": "DUPI_cyp_substrates_bleed", "index_drug": "DUPILUMAB", "window": ("20240913", "AD"), "codrug_generics": ["WARFARIN", "THEOPHYLLINE", "CYCLOSPORINE"], "codrug_label": "Narrow-therapeutic-index CYP substrates", "event_label": "Haemorrhage cluster", "event_mode": "pt_set", "event_pts": {"HAEMORRHAGE", "INTERNATIONAL NORMALISED RATIO INCREASED", "GASTROINTESTINAL HAEMORRHAGE", "EPISTAXIS", "CONTUSION"}, "label_anchor": "Section 12.3 CYP450-substrate pharmacology check (no formal Section 7 on label)", "negative_control": False},
    {"ddi_id": "DUPI_ics_laba_asthma", "index_drug": "DUPILUMAB", "window": ("20240913", "AD"), "codrug_generics": ["FLUTICASONE", "SALMETEROL", "BUDESONIDE", "FORMOTEROL"], "codrug_label": "Inhaled corticosteroid or LABA", "event_label": "Asthma (PT)", "event_mode": "pt_set", "event_pts": ASTHMA_PT, "label_anchor": "Inhaled controller co-therapy and asthma PT", "negative_control": False},
    {"ddi_id": "LEB_acetaminophen_infection_negctrl", "index_drug": "LEBRIKIZUMAB", "window": ("20240913", "AD"), "codrug_generics": ["ACETAMINOPHEN", "PARACETAMOL"], "codrug_label": "Acetaminophen (negative-control co-drug)", "event_label": "Serious infection (serious=1 + cluster)", "event_mode": "serious_cluster", "event_pts": INFECTION_CLUSTER, "label_anchor": "No CYP or immunosuppression directive for acetaminophen", "negative_control": True},
    {"ddi_id": "NEMO_omeprazole_pemphigoid_negctrl", "index_drug": "NEMOLIZUMAB", "window": ("20241213", "AD"), "codrug_generics": ["OMEPRAZOLE"], "codrug_label": "Omeprazole (negative-control co-drug)", "event_label": "Pemphigoid (PT)", "event_mode": "pt_set", "event_pts": PEMPHIGOID_PT, "label_anchor": "No pemphigoid directive for a proton-pump inhibitor", "negative_control": True},
    {"ddi_id": "DUPI_csa_herpes", "index_drug": "DUPILUMAB", "window": ("20240913", "AD"), "codrug_generics": ["CYCLOSPORINE"], "codrug_label": "Cyclosporine", "event_label": "Herpes cluster", "event_mode": "pt_set", "event_pts": HERPES_CLUSTER, "label_anchor": "Calcineurin-inhibitor co-therapy and herpes cluster", "negative_control": False},
]


def _background_rate(codrugs: list[str], index_drug: str, start: str, ind_q: str, mode: str, pts: set[str]) -> tuple[int, int]:
    base = f"({build_ddi_codrug_expr(codrugs)}) AND NOT ({DRUG_QUERIES[index_drug]}) AND {ind_q} AND receivedate:[{start} TO {SNAPSHOT_END}]"
    n_tot = _openfda_count(base)
    if n_tot == 0:
        return 0, 0
    if mode == "death_flag":
        clause = "seriousnessdeath:1"
    elif mode == "serious_cluster":
        clause = "serious:1 AND (" + " OR ".join(f'patient.reaction.reactionmeddrapt.exact:"{p}"' for p in sorted(pts)) + ")"
    else:
        clause = "(" + " OR ".join(f'patient.reaction.reactionmeddrapt.exact:"{p}"' for p in sorted(pts)) + ")"
    return _openfda_count(f"{base} AND {clause}"), n_tot


def run_ddi(pn_terms: list[str], ad_terms: list[str]) -> pd.DataFrame:
    ind = {"PN": (_ind_exact_query(pn_terms), {_norm_ind(t) for t in pn_terms}), "AD": (_ind_exact_query(ad_terms), {_norm_ind(t) for t in ad_terms})}
    rows = []
    for sc in DDI_SCENARIOS:
        start, family = sc["window"]
        iq, iset = ind[family]
        q = f"({DRUG_QUERIES[sc['index_drug']]}) AND {build_ddi_codrug_expr(sc['codrug_generics'])} AND {iq} AND receivedate:[{start} TO {SNAPSHOT_END}]"
        cfile = build_query_cache_path(f"ddi_{sc['ddi_id']}", q)
        recs = fetch_all_records(_openfda_event_url(q), cache_file=cfile, page_size=100, record_projector=_slim_record) if _openfda_count(q) else []
        aligned = []
        for r in recs:
            drug_ok = _record_matches_drug(r, sc["index_drug"])
            ind_ok = _record_matches_indication(r, sc["index_drug"], iset, "report_level_indication")
            co_ok, _ = _record_has_systemic_codrug(r, sc["codrug_generics"])
            if drug_ok and ind_ok and co_ok:
                aligned.append(r)
        if len(aligned) != len(recs):
            raise RuntimeError(f"DDI query/classifier mismatch for {sc['ddi_id']}: {len(aligned)} of {len(recs)}")
        # Index-only denominator inside the same indication window, excluding the co-drug.
        index_q = f"({DRUG_QUERIES[sc['index_drug']]}) AND NOT {build_ddi_codrug_expr(sc['codrug_generics'])} AND {iq} AND receivedate:[{start} TO {SNAPSHOT_END}]"
        # Exposed vs index-without-codrug is not downloaded in full for dupilumab. Use counts for the 2x2 and the exposed download for clustering.
        n_exp = len(aligned)
        a_ev = sum(1 for r in aligned if _record_matches_endpoint(r, sc["event_mode"], sc["event_pts"]))
        n_unexp = _openfda_count(index_q)
        if sc["event_mode"] == "death_flag":
            c_clause = "seriousnessdeath:1"
        elif sc["event_mode"] == "serious_cluster":
            c_clause = "serious:1 AND (" + " OR ".join(f'patient.reaction.reactionmeddrapt.exact:"{p}"' for p in sorted(sc["event_pts"])) + ")"
        else:
            c_clause = "(" + " OR ".join(f'patient.reaction.reactionmeddrapt.exact:"{p}"' for p in sorted(sc["event_pts"])) + ")"
        c_ev = _openfda_count(f"{index_q} AND {c_clause}") if n_unexp else 0
        res = safe_fisher_2x2(a_ev, n_exp - a_ev, c_ev, n_unexp - c_ev)
        bg_ev, bg_n = _background_rate(sc["codrug_generics"], sc["index_drug"], start, iq, sc["event_mode"], sc["event_pts"])
        clusters = _deduplicate_patient_clusters(aligned, sc["event_pts"], sc["event_mode"])
        rows.append(
            {
                "ddi_id": sc["ddi_id"],
                "index_drug": sc["index_drug"],
                "codrug_label": sc["codrug_label"],
                "event_label": sc["event_label"],
                "negative_control": sc["negative_control"],
                "label_anchor": sc["label_anchor"],
                "window_start": start,
                "window_end": SNAPSHOT_END,
                "indication_family": family,
                "n_exposed": n_exp,
                "n_exposed_events": a_ev,
                "n_index_without_codrug": n_unexp,
                "n_index_without_codrug_events": c_ev,
                "or_reported": res["or_reported"],
                "ci95_low": res["ci95_low"],
                "ci95_high": res["ci95_high"],
                "fisher_p": res["fisher_p"],
                "or_method": res["or_method"],
                "proportion_ratio": res["proportion_ratio"],
                "query_alignment_fraction": round(len(aligned) / len(recs), 6) if recs else float("nan"),
                "background_codrug_without_index_events": bg_ev,
                "background_codrug_without_index_total": bg_n,
                "background_pct": round(100.0 * bg_ev / bg_n, 3) if bg_n else float("nan"),
                "cluster_n": clusters["n_clusters"],
                "cluster_event_n": clusters["a_clusters"],
                "cluster_n_collapsed": clusters["n_collapsed"],
                "cluster_max_size": clusters["max_cluster_size"],
                "cluster_note": "Exposed-arm-only heuristic union-find; unexposed denominator is not deduplicated; not a confirmed case series",
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty and df["fisher_p"].notna().any():
        ok = df.index[np.isfinite(df["fisher_p"].astype(float))]
        q = np.full(len(df), np.nan)
        if len(ok):
            _, qq, _, _ = multipletests(df.loc[ok, "fisher_p"].astype(float), method="fdr_bh")
            q[list(ok)] = qq
        df["fdr_bh"] = q
    df.to_csv(RESULTS_DIR / "faers_ddi_forensics.csv", index=False)
    return df


def main() -> None:
    print("[1/3] FDA labels, DailyMed, Drugs@FDA")
    labels = audit_2026_fda_labels()
    print(labels[["brand", "application_number", "original_fda_approval_date", "label_effective_date"]].to_string(index=False))
    meta = fetch_json("https://api.fda.gov/drug/event.json?limit=1", cache_dir=CACHE_DIR)
    snapshot = str((meta.get("meta") or {}).get("last_updated") or "")
    print("[2/3] FAERS head-to-head. OpenFDA snapshot", snapshot)
    endpoints, strata, align = run_faers(snapshot)
    print(strata.to_string(index=False))
    print("alignment min", float(align["alignment_fraction"].min()))
    print("[3/3] DDI")
    terms = json.loads((RESULTS_DIR / "faers_indication_terms.json").read_text(encoding="utf-8"))
    ddi = run_ddi(terms["prurigo_nodularis"], terms["atopic_dermatitis"])
    summary = {
        "openfda_last_updated": snapshot,
        "window_end": SNAPSHOT_END,
        "n_endpoint_rows": int(len(endpoints)),
        "n_ddi_scenarios": int(len(ddi)),
        "alignment_min": float(align["alignment_fraction"].min()) if len(align) else None,
        "shared_safetyreportids_in_endpoint_table": int(endpoints["shared_safetyreportids"].max()) if len(endpoints) else 0,
    }
    (RESULTS_DIR / "faers_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
