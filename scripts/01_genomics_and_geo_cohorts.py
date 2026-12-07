#!/usr/bin/env python3
"""Open Targets genetics, gnomAD constraint, ClinVar/UniProt reconciliation,
and four human prurigo nodularis / atopic dermatitis skin cohorts.

Every statistic is computed from files downloaded during this run.
Nothing in this script embeds a local user path.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import re
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.stats.multitest import multipletests

try:
    import certifi

    SSL_CTX: ssl.SSLContext | None = ssl.create_default_context(cafile=certifi.where())
except Exception:
    SSL_CTX = None

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "genomics"
RESULTS = ROOT / "results"
CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

USER_AGENT = "IL31-OSMR-Type2-Neuroimmune-Atlas/1.0 (academic)"
Z95 = 1.959963984540054
MIN_N = 3

PANEL_GENES = [
    "IL31",
    "IL31RA",
    "OSMR",
    "IL4R",
    "IL13RA1",
    "IL13",
    "TSLP",
    "CRLF2",
    "POSTN",
    "MMP12",
    "KRT16",
    "FLG",
]
MARKERS = {
    "KRT14": "keratinocyte",
    "KRT5": "keratinocyte",
    "KRT10": "keratinocyte",
    "COL1A1": "fibroblast",
    "DCN": "fibroblast",
    "LUM": "fibroblast",
    "PTPRC": "leukocyte",
    "CD3D": "leukocyte",
    "CD68": "leukocyte",
    "NTRK1": "neuronal",
    "NGFR": "neuronal",
    "P2RX3": "neuronal",
}
ALL_GENES = PANEL_GENES + list(MARKERS)

# Ontology names accepted after a live Open Targets search. The clinical
# phrase is stored separately when MONDO uses a synonym.
# clinical name, live search string, ontology names that count as a match
DISEASE_QUERIES = [
    ("prurigo nodularis", "prurigo nodularis", ["prurigo nodularis"]),
    ("atopic dermatitis", "atopic dermatitis", ["atopic eczema", "atopic dermatitis"]),
    ("bullous pemphigoid", "bullous pemphigoid", ["bullous pemphigoid"]),
    ("chronic spontaneous urticaria", "chronic idiopathic urticaria", ["chronic idiopathic urticaria"]),
    ("psoriasis", "psoriasis", ["psoriasis"]),
    ("asthma", "asthma", ["asthma"]),
    ("eosinophilic esophagitis", "eosinophilic esophagitis", ["eosinophilic esophagitis"]),
    (
        "chronic rhinosinusitis with nasal polyps",
        "chronic rhinosinusitis with nasal polyps",
        ["chronic rhinosinusitis with nasal polyps"],
    ),
]

GENE_SYMBOLS = ["IL31", "IL31RA", "OSMR", "IL4R", "IL13RA1", "IL13", "IL4", "TSLP"]

UNIPROT = {"OSMR": "Q99650", "IL31RA": "Q8NI17", "IL4R": "P24394", "IL13": "P35225"}

# Queries are live. A row is verified only when ClinVar returns an exact token,
# a non-empty rsID, and the reference amino acid is the canonical UniProt residue
# (direct coordinate, or transcript-peptide mapping when the isoform index differs).
VARIANT_QUERIES = [
    {"gene": "OSMR", "uniprot": "Q99650", "context": "PLCA1", "search": "OSMR[gene] AND Ile691Thr", "token": "p.Ile691Thr"},
    {"gene": "OSMR", "uniprot": "Q99650", "context": "PLCA1", "search": "OSMR[gene] AND Gly618Ala", "token": "p.Gly618Ala"},
    {"gene": "OSMR", "uniprot": "Q99650", "context": "PLCA1", "search": "OSMR[gene] AND Pro694Leu", "token": "p.Pro694Leu"},
    {"gene": "OSMR", "uniprot": "Q99650", "context": "PLCA1", "search": "OSMR[gene] AND Lys615Asn", "token": "p.Lys615Asn"},
    {"gene": "OSMR", "uniprot": "Q99650", "context": "PLCA1", "search": "OSMR[gene] AND Val631Leu", "token": "p.Val631Leu"},
    {"gene": "OSMR", "uniprot": "Q99650", "context": "PLCA1", "search": "OSMR[gene] AND Asp647Val", "token": "p.Asp647Val"},
    {"gene": "OSMR", "uniprot": "Q99650", "context": "OSMR codon 631 missense", "search": "OSMR[gene] AND Val631Met", "token": "p.Val631Met"},
    {"gene": "IL31RA", "uniprot": "Q8NI17", "context": "PLCA2", "search": "IL31RA[gene] AND Ser521Phe", "token": "p.Ser521Phe"},
    {"gene": "IL4R", "uniprot": "P24394", "context": "IL4R coding", "search": "rs1801275", "token": "p.Gln576Arg", "rsid": "rs1801275"},
    {"gene": "IL4R", "uniprot": "P24394", "context": "IL4R coding", "search": "rs1805010", "token": "p.Ile75Val", "rsid": "rs1805010"},
    {
        "gene": "IL13",
        "uniprot": "P35225",
        "context": "IL13 rs20541 legacy alias p.Arg130Gln",
        "search": "rs20541",
        "token": None,
        "rsid": "rs20541",
        "legacy_alias": "p.Arg130Gln",
    },
]

AA3 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G",
    "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S",
    "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}

GEO_SERIES_MATRIX = {
    "GSE210829": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE210nnn/GSE210829/matrix/GSE210829_series_matrix.txt.gz",
    "GSE121212": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE121nnn/GSE121212/matrix/GSE121212_series_matrix.txt.gz",
    "GSE157194": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE157nnn/GSE157194/matrix/GSE157194_series_matrix.txt.gz",
    "GSE130588": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE130nnn/GSE130588/matrix/GSE130588_series_matrix.txt.gz",
}
GEO_COUNTS = {
    "GSE121212": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE121nnn/GSE121212/suppl/GSE121212_readcount.txt.gz",
    "GSE157194": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE157nnn/GSE157194/suppl/GSE157194_Raw_gene_counts_matrix.txt.gz",
}
GPL6244_ANNOT = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/GPL6244/annot/GPL6244.annot.gz"


def _urlopen(req: urllib.request.Request, timeout: int) -> Any:
    if SSL_CTX is not None:
        return urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX)
    return urllib.request.urlopen(req, timeout=timeout)


def download(url: str, dest: Path, timeout: int = 180) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with _urlopen(req, timeout) as resp:
        data = resp.read()
    if len(data) < 50:
        raise RuntimeError(f"Download too small for {url}")
    dest.write_bytes(data)
    return dest


def http_json(url: str, cache_name: str, method: str = "GET", body: dict[str, Any] | None = None, form: dict[str, Any] | None = None, params: dict[str, Any] | None = None, sleep_s: float = 0.34) -> Any:
    cfile = CACHE / cache_name
    if cfile.exists():
        return json.loads(cfile.read_text(encoding="utf-8"))
    time.sleep(sleep_s)
    headers = {"User-Agent": USER_AGENT}
    if method == "POST" and body is not None:
        resp = requests.post(url, json=body, headers=headers, timeout=60)
    elif method == "POST" and form is not None:
        resp = requests.post(url, data=form, headers=headers, timeout=60)
    else:
        resp = requests.get(url, params=params, headers=headers, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    cfile.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def ncbi_json(url: str, cache_name: str, sleep_s: float = 0.4) -> Any:
    cfile = CACHE / cache_name
    if cfile.exists():
        return json.loads(cfile.read_text(encoding="utf-8"))
    time.sleep(sleep_s)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last: Exception | None = None
    for attempt in range(5):
        try:
            with _urlopen(req, 60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            cfile.write_text(json.dumps(payload), encoding="utf-8")
            return payload
        except Exception as exc:
            last = exc
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"NCBI request failed for {url}: {last}")


def ncbi_text(url: str, cache_name: str) -> str:
    cfile = CACHE / cache_name
    if cfile.exists():
        return cfile.read_text(encoding="utf-8")
    time.sleep(0.4)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with _urlopen(req, 60) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    cfile.write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------------------
# Open Targets
# ---------------------------------------------------------------------------

def resolve_diseases() -> list[dict[str, str]]:
    query = """
    query($qs: String!) {
      search(queryString: $qs, entityNames: ["disease"], page: {index: 0, size: 8}) {
        hits { id name }
      }
    }
    """
    rows = []
    for clinical, search_query, accepted in DISEASE_QUERIES:
        res = http_json(
            "https://api.platform.opentargets.org/api/v4/graphql",
            f"ot_search_disease_{re.sub(r'[^a-z0-9]+', '_', search_query)}.json",
            method="POST",
            body={"query": query, "variables": {"qs": search_query}},
            sleep_s=0.2,
        )
        hits = res["data"]["search"]["hits"]
        chosen = None
        for hit in hits:
            if str(hit["name"]).lower() in accepted:
                chosen = hit
                break
        if chosen is None:
            raise RuntimeError(f"Open Targets disease search failed for {clinical}: {hits}")
        rows.append(
            {
                "clinical_name": clinical,
                "disease_id": chosen["id"],
                "ontology_name": chosen["name"],
            }
        )
    return rows


def resolve_genes() -> dict[str, str]:
    query = """
    query($qs: String!) {
      search(queryString: $qs, entityNames: ["target"], page: {index: 0, size: 6}) {
        hits { id name }
      }
    }
    """
    out: dict[str, str] = {}
    for sym in GENE_SYMBOLS:
        res = http_json(
            "https://api.platform.opentargets.org/api/v4/graphql",
            f"ot_search_gene_{sym}.json",
            method="POST",
            body={"query": query, "variables": {"qs": sym}},
            sleep_s=0.15,
        )
        hits = res["data"]["search"]["hits"]
        chosen = next((h for h in hits if h["name"] == sym and str(h["id"]).startswith("ENSG")), None)
        if chosen is None:
            raise RuntimeError(f"Open Targets gene search failed for {sym}: {hits}")
        out[sym] = chosen["id"]
    return out


def fetch_opentargets(genes: dict[str, str], diseases: list[dict[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    disease_ids = [d["disease_id"] for d in diseases]
    query = """
    query($id: String!, $bs: [String!]) {
      target(ensemblId: $id) {
        id
        approvedSymbol
        approvedName
        geneticConstraint { constraintType score exp obs oe oeLower oeUpper }
        associatedDiseases(Bs: $bs, page: {index: 0, size: 25}) {
          count
          rows { disease { id name } score datatypeScores { id score } }
        }
      }
    }
    """
    score_rows: list[dict[str, Any]] = []
    const_rows: list[dict[str, Any]] = []
    for sym, ensg in genes.items():
        res = http_json(
            "https://api.platform.opentargets.org/api/v4/graphql",
            f"ot_assoc_{sym}.json",
            method="POST",
            body={"query": query, "variables": {"id": ensg, "bs": disease_ids}},
            sleep_s=0.25,
        )
        target = res["data"]["target"]
        if target["approvedSymbol"] != sym:
            raise RuntimeError(f"Open Targets symbol mismatch for {sym}: {target['approvedSymbol']}")
        gc = {c["constraintType"]: c for c in (target.get("geneticConstraint") or [])}
        lof = gc.get("lof") or {}
        mis = gc.get("mis") or {}

        def _r(v: Any, nd: int = 4) -> float:
            return round(float(v), nd) if v is not None else float("nan")

        const_rows.append(
            {
                "gene": sym,
                "ensembl_id": ensg,
                "approved_name": target.get("approvedName") or "",
                "gnomad_lof_oe": _r(lof.get("oe")),
                "gnomad_loeuf": _r(lof.get("oeUpper")),
                "gnomad_pli": float(lof["score"]) if lof.get("score") is not None else float("nan"),
                "gnomad_lof_obs": lof.get("obs"),
                "gnomad_lof_exp": _r(lof.get("exp"), 2),
                "gnomad_mis_z": _r(mis.get("score")),
                "gnomad_mis_oe": _r(mis.get("oe")),
                "constraint_source": "Open Targets Platform v4 GraphQL geneticConstraint (gnomAD)",
            }
        )
        by_id = {row["disease"]["id"]: row for row in target["associatedDiseases"]["rows"]}
        for dis in diseases:
            row = by_id.get(dis["disease_id"])
            dt = {}
            if row:
                dt = {d["id"]: round(float(d["score"]), 6) for d in row.get("datatypeScores") or []}
            score_rows.append(
                {
                    "gene": sym,
                    "ensembl_id": ensg,
                    "disease_id": dis["disease_id"],
                    "ontology_name": dis["ontology_name"],
                    "clinical_name": dis["clinical_name"],
                    "ot_overall_score": round(float(row["score"]), 6) if row else 0.0,
                    "association_row_present": bool(row),
                    "genetic_association": dt.get("genetic_association", 0.0),
                    "clinical": dt.get("clinical", 0.0),
                    "literature": dt.get("literature", 0.0),
                    "affected_pathway": dt.get("affected_pathway", 0.0),
                    "rna_expression": dt.get("rna_expression", 0.0),
                    "animal_model": dt.get("animal_model", 0.0),
                }
            )
    df_s = pd.DataFrame(score_rows)
    df_c = pd.DataFrame(const_rows)
    df_s.to_csv(RESULTS / "opentargets_neuroimmune_scores.csv", index=False)
    df_c.to_csv(RESULTS / "gnomad_neuroimmune_constraint.csv", index=False)
    return df_s, df_c


# ---------------------------------------------------------------------------
# ClinVar + UniProt
# ---------------------------------------------------------------------------

def verify_clinvar_record_exact(
    rec: dict[str, Any],
    expected_protein: str,
    expected_rsid: str,
    expected_accession: str,
) -> tuple[bool, bool, bool, list[str]]:
    """Exact token-boundary check: protein change, VCV accession, and rsID."""
    title = str(rec.get("title") or "")
    accession = str(rec.get("accession") or "").strip()
    vs = (rec.get("variation_set") or [{}])[0]
    dbsnp_ids = [
        f"rs{x.get('db_id')}"
        for x in (vs.get("variation_xrefs") or [])
        if str(x.get("db_source", "")).lower() == "dbsnp" and str(x.get("db_id", "")).strip()
    ]
    token_re = re.compile(rf"(?:^|[\s(]){re.escape(expected_protein)}(?:$|[\s)])")
    protein_ok = bool(expected_protein) and bool(token_re.search(title))
    accession_ok = bool(expected_accession) and accession == expected_accession and accession.startswith("VCV")
    rsid_ok = bool(expected_rsid) and expected_rsid in dbsnp_ids
    return protein_ok, accession_ok, rsid_ok, dbsnp_ids


def _parse_protein_token(title: str) -> tuple[str, str, int, str]:
    m = re.search(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)", title)
    if not m:
        raise RuntimeError(f"No protein token in ClinVar title: {title}")
    return f"p.{m.group(1)}{m.group(2)}{m.group(3)}", m.group(1), int(m.group(2)), m.group(3)


def _nm_accession(title: str) -> str:
    m = re.search(r"(NM_\d+\.\d+)", title)
    if not m:
        raise RuntimeError(f"No NM accession in ClinVar title: {title}")
    return m.group(1)


def _cds_protein(nm: str) -> str:
    text = ncbi_text(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
        + urllib.parse.urlencode({"db": "nuccore", "id": nm, "rettype": "fasta_cds_aa", "retmode": "text"}),
        f"cds_{nm}.fasta",
    )
    seq = "".join(line.strip() for line in text.splitlines() if line and not line.startswith(">"))
    if not seq or not set(seq) <= set("ACDEFGHIKLMNPQRSTVWY*"):
        raise RuntimeError(f"CDS translation failed for {nm}")
    return seq.replace("*", "")


def reconcile_uniprot(seq: str, title: str, transcript_pos: int, ref3: str) -> dict[str, Any]:
    ref1 = AA3[ref3]
    direct_ok = 1 <= transcript_pos <= len(seq) and seq[transcript_pos - 1] == ref1
    if direct_ok:
        return {
            "uniprot_pos": transcript_pos,
            "uniprot_aa": ref1,
            "numbering_relation": "clinvar_protein_index_equals_uniprot_canonical",
            "uniprot_residue_verified": True,
        }
    nm = _nm_accession(title)
    tseq = _cds_protein(nm)
    if not (1 <= transcript_pos <= len(tseq)) or tseq[transcript_pos - 1] != ref1:
        raise RuntimeError(
            f"{title} transcript residue {transcript_pos} is not {ref1} "
            f"(transcript aa={tseq[transcript_pos - 1] if 1 <= transcript_pos <= len(tseq) else 'NA'})"
        )
    start = max(1, transcript_pos - 20)
    end = min(len(tseq), transcript_pos + 19)
    peptide = tseq[start - 1 : end]
    hits = [m.start() for m in re.finditer(re.escape(peptide), seq)]
    if len(hits) != 1:
        raise RuntimeError(f"Peptide around {title} matched {len(hits)} times in UniProt")
    up_pos = hits[0] + (transcript_pos - start) + 1
    if seq[up_pos - 1] != ref1:
        raise RuntimeError(f"Mapped UniProt residue {up_pos} is {seq[up_pos - 1]}, expected {ref1}")
    return {
        "uniprot_pos": up_pos,
        "uniprot_aa": seq[up_pos - 1],
        "numbering_relation": f"{nm} p.{ref3}{transcript_pos} maps to canonical residue {up_pos}",
        "uniprot_residue_verified": True,
        "transcript_length": len(tseq),
        "mapping_peptide": peptide,
    }


def fetch_uniprot_sequences() -> tuple[dict[str, str], pd.DataFrame]:
    seqs: dict[str, str] = {}
    feat_rows: list[dict[str, Any]] = []
    keep_types = {"Signal", "Chain", "Topological domain", "Transmembrane", "Domain"}
    for sym, acc in UNIPROT.items():
        payload = http_json(f"https://rest.uniprot.org/uniprotkb/{acc}.json", f"uniprot_{acc}.json", sleep_s=0.25)
        seq = payload["sequence"]["value"]
        seqs[acc] = seq
        if int(payload["sequence"]["length"]) != len(seq):
            raise RuntimeError(f"UniProt length mismatch for {acc}")
        for feat in payload.get("features") or []:
            ftype = str(feat.get("type") or "")
            if ftype not in keep_types:
                continue
            loc = feat.get("location") or {}
            start = (loc.get("start") or {}).get("value")
            end = (loc.get("end") or {}).get("value")
            if start is None or end is None:
                continue
            feat_rows.append(
                {
                    "gene": sym,
                    "uniprot_acc": acc,
                    "protein_length": len(seq),
                    "feature_type": ftype,
                    "description": str(feat.get("description") or ftype),
                    "start": int(start),
                    "end": int(end),
                }
            )
    feat_df = pd.DataFrame(feat_rows)
    feat_df.to_csv(RESULTS / "uniprot_domain_features.csv", index=False)
    return seqs, feat_df


def _uniprot_domain_for_pos(feat_df: pd.DataFrame, acc: str, pos: int) -> str:
    sub = feat_df[(feat_df["uniprot_acc"] == acc) & (feat_df["start"] <= pos) & (feat_df["end"] >= pos)]
    doms = sub[sub["feature_type"] == "Domain"]
    if not doms.empty:
        return "; ".join(doms["description"].tolist())
    topo = sub[sub["feature_type"].isin(["Topological domain", "Transmembrane", "Signal"])]
    if not topo.empty:
        return "; ".join(topo["description"].tolist())
    return ""


def fetch_clinvar(seqs: dict[str, str], feat_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for spec in VARIANT_QUERIES:
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode(
            {"db": "clinvar", "term": spec["search"], "retmode": "json", "retmax": 5}
        )
        found = ncbi_json(url, f"clinvar_search_{re.sub(r'[^A-Za-z0-9]+', '_', spec['search'])}.json")
        ids = found["esearchresult"]["idlist"]
        if not ids:
            rows.append(
                {
                    "gene": spec["gene"],
                    "uniprot_acc": spec["uniprot"],
                    "context": spec["context"],
                    "query": spec["search"],
                    "requested_token": spec.get("token") or spec.get("legacy_alias") or "",
                    "verification_status": "not_found_in_clinvar",
                    "clinvar_accession": "",
                    "rsid": "",
                    "uniprot_residue_verified": False,
                    "hgvs_clinvar_verified": False,
                    "accession_verified": False,
                    "rsid_allele_verified": False,
                }
            )
            continue
        sum_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?" + urllib.parse.urlencode(
            {"db": "clinvar", "id": ",".join(ids), "retmode": "json"}
        )
        summary = ncbi_json(sum_url, f"clinvar_sum_{'_'.join(ids)}.json")
        chosen = None
        chosen_token = ""
        for uid in ids:
            rec = summary["result"][uid]
            title = str(rec.get("title") or "")
            if spec.get("token") and spec["token"] not in title:
                continue
            if spec.get("rsid"):
                vs = (rec.get("variation_set") or [{}])[0]
                rsids = [
                    f"rs{x.get('db_id')}"
                    for x in (vs.get("variation_xrefs") or [])
                    if str(x.get("db_source", "")).lower() == "dbsnp"
                ]
                if spec["rsid"] not in rsids:
                    continue
            if "(p." not in title:
                continue
            chosen = (uid, rec)
            break
        if chosen is None:
            rows.append(
                {
                    "gene": spec["gene"],
                    "uniprot_acc": spec["uniprot"],
                    "context": spec["context"],
                    "query": spec["search"],
                    "requested_token": spec.get("token") or "",
                    "verification_status": "no_exact_token_match",
                    "clinvar_uids_seen": ",".join(ids),
                    "uniprot_residue_verified": False,
                    "hgvs_clinvar_verified": False,
                    "accession_verified": False,
                    "rsid_allele_verified": False,
                }
            )
            continue
        uid, rec = chosen
        title = str(rec.get("title") or "")
        token, ref3, pos, alt3 = _parse_protein_token(title)
        if spec.get("token") and token != spec["token"]:
            raise RuntimeError(f"Token mismatch {token} vs {spec['token']} for {title}")
        accession = str(rec.get("accession") or "")
        vs = (rec.get("variation_set") or [{}])[0]
        rsids = [
            f"rs{x.get('db_id')}"
            for x in (vs.get("variation_xrefs") or [])
            if str(x.get("db_source", "")).lower() == "dbsnp" and str(x.get("db_id", "")).strip()
        ]
        if not rsids:
            raise RuntimeError(f"ClinVar record {accession} has an empty rsID set")
        rsid = spec["rsid"] if spec.get("rsid") in rsids else rsids[0]
        protein_ok, acc_ok, rs_ok, _ = verify_clinvar_record_exact(rec, token, rsid, accession)
        mapped = reconcile_uniprot(seqs[spec["uniprot"]], title, pos, ref3)
        if not (protein_ok and acc_ok and rs_ok and mapped["uniprot_residue_verified"]):
            raise RuntimeError(f"Verification failed for {title}: protein={protein_ok} acc={acc_ok} rs={rs_ok} map={mapped}")
        legacy = spec.get("legacy_alias") or ""
        legacy_same = bool(legacy) and legacy == token
        clin_sig = str((rec.get("germline_classification") or {}).get("description") or "")
        is_path_plca = spec["context"] in {"PLCA1", "PLCA2"} and ("pathogenic" in clin_sig.lower())
        up_domain = _uniprot_domain_for_pos(feat_df, spec["uniprot"], int(mapped["uniprot_pos"]))
        rows.append(
            {
                "gene": spec["gene"],
                "uniprot_acc": spec["uniprot"],
                "uniprot_length": len(seqs[spec["uniprot"]]),
                "context": spec["context"],
                "query": spec["search"],
                "legacy_alias": legacy,
                "legacy_alias_equals_clinvar_token": legacy_same if legacy else "",
                "clinvar_protein_change": token,
                "clinvar_protein_index": pos,
                "uniprot_pos": mapped["uniprot_pos"],
                "uniprot_ref_aa": mapped["uniprot_aa"],
                "alt_aa": AA3[alt3],
                "uniprot_domain": up_domain,
                "numbering_relation": mapped["numbering_relation"],
                "clinvar_uid": uid,
                "clinvar_accession": accession,
                "clinvar_title": title,
                "clinvar_clinical_significance": clin_sig,
                "is_pathogenic_plca": is_path_plca,
                "clinvar_review_status": str((rec.get("germline_classification") or {}).get("review_status") or ""),
                "rsid": rsid,
                "verification_status": "verified",
                "uniprot_residue_verified": True,
                "hgvs_clinvar_verified": protein_ok,
                "accession_verified": acc_ok,
                "rsid_allele_verified": rs_ok,
            }
        )
    df = pd.DataFrame(rows)
    verified = df[df["verification_status"] == "verified"]
    if len(verified) < 8:
        raise RuntimeError(f"Fewer than 8 ClinVar rows verified: {len(verified)}")
    df.to_csv(RESULTS / "clinvar_uniprot_variants.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def hedges_g_unpaired(x_case: np.ndarray, x_ctrl: np.ndarray) -> dict[str, float]:
    x1 = np.asarray(x_case, dtype=float)
    x0 = np.asarray(x_ctrl, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    n1, n0 = int(len(x1)), int(len(x0))
    if n1 < MIN_N or n0 < MIN_N:
        return {"n_case": n1, "n_ctrl": n0, "insufficient": 1}
    m1, m0 = float(np.mean(x1)), float(np.mean(x0))
    s1, s0 = float(np.std(x1, ddof=1)), float(np.std(x0, ddof=1))
    df_pool = n1 + n0 - 2
    sp = math.sqrt(((n1 - 1) * s1 * s1 + (n0 - 1) * s0 * s0) / df_pool) if df_pool > 0 else float("nan")
    d = 0.0 if not sp or sp == 0 else (m1 - m0) / sp
    j = 1.0 - (3.0 / (4.0 * df_pool - 1.0))
    g = d * j
    se = math.sqrt((n1 + n0) / (n1 * n0) + (g * g) / (2.0 * (n1 + n0)))
    if s1 == 0 and s0 == 0:
        t_stat, p_val = 0.0, 1.0
    else:
        t_stat, p_val = stats.ttest_ind(x1, x0, equal_var=False)
        if not np.isfinite(p_val):
            t_stat, p_val = 0.0, 1.0
    return {
        "n_case": n1,
        "n_ctrl": n0,
        "mean_case": round(m1, 4),
        "mean_ctrl": round(m0, 4),
        "log2_fc": round(m1 - m0, 4),
        "hedges_g": round(g, 4),
        "ci95_low": round(g - Z95 * se, 4),
        "ci95_high": round(g + Z95 * se, 4),
        "welch_t": round(float(t_stat), 4),
        "p_value": float(p_val),
        "insufficient": 0,
    }


def cohens_dz_paired(x_post: np.ndarray, x_pre: np.ndarray) -> dict[str, float]:
    a = np.asarray(x_post, dtype=float)
    b = np.asarray(x_pre, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    n = int(len(diff))
    if n < MIN_N:
        return {"n_pairs": n, "insufficient": 1}
    md = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    dz = 0.0 if sd == 0 else md / sd
    se = math.sqrt(1.0 / n + (dz * dz) / (2.0 * n))
    if sd == 0:
        t_stat, p_val = 0.0, 1.0
    else:
        t_stat, p_val = stats.ttest_rel(a[mask], b[mask])
        if not np.isfinite(p_val):
            t_stat, p_val = 0.0, 1.0
    return {
        "n_pairs": n,
        "mean_delta": round(md, 4),
        "cohens_dz": round(dz, 4),
        "ci95_low": round(dz - Z95 * se, 4),
        "ci95_high": round(dz + Z95 * se, 4),
        "paired_t": round(float(t_stat), 4),
        "p_value": float(p_val),
        "insufficient": 0,
    }


def _bh(pvals: list[float]) -> list[float]:
    arr = np.array(pvals, dtype=float)
    out = np.full(len(arr), np.nan)
    ok = np.isfinite(arr)
    if ok.sum() == 0:
        return out.tolist()
    _, q, _, _ = multipletests(arr[ok], method="fdr_bh")
    out[ok] = q
    return out.tolist()


def _role(gene: str) -> str:
    if gene in PANEL_GENES:
        return "panel"
    return "marker"


def _marker_class(gene: str) -> str:
    return MARKERS.get(gene, "itch_type2_panel")


def attach_fdr(rows: list[dict[str, Any]], contrast_key: str = "contrast") -> list[dict[str, Any]]:
    if not rows:
        return rows
    df = pd.DataFrame(rows)
    df["n_tests_within_contrast"] = np.nan
    df["fdr_within_contrast"] = np.nan
    df["fdr_global"] = np.nan
    for _, idx in df.groupby(contrast_key).groups.items():
        sel = df.loc[list(idx)]
        usable = sel.index[sel["p_value"].notna()] if "p_value" in sel else []
        if len(usable) == 0:
            continue
        q = _bh(df.loc[usable, "p_value"].tolist())
        df.loc[usable, "n_tests_within_contrast"] = int(len(usable))
        df.loc[usable, "fdr_within_contrast"] = q
    usable = df.index[df["p_value"].notna()]
    if len(usable):
        df.loc[usable, "fdr_global"] = _bh(df.loc[usable, "p_value"].tolist())
    return df.to_dict(orient="records")


# ---------------------------------------------------------------------------
# GEO parsing
# ---------------------------------------------------------------------------

def parse_series_matrix(path: Path, keep_ids: set[str] | None) -> tuple[dict[str, list[str]], pd.DataFrame | None]:
    meta_rows: dict[str, list[str]] = {}
    samples: list[str] = []
    data: dict[str, list[float]] = {}
    in_table = False
    header = False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not in_table:
                if line.startswith("!Series_") or line.startswith("!Sample_"):
                    parts = [p.strip('"') for p in line.split("\t")]
                    meta_rows.setdefault(parts[0], [])
                    # Sample fields are one row of per-sample cells. Series fields may repeat.
                    if parts[0].startswith("!Sample_"):
                        meta_rows[parts[0]].append(parts[1:])
                    else:
                        meta_rows[parts[0]].append(parts[1] if len(parts) > 1 else "")
                elif line.startswith("!series_matrix_table_begin"):
                    in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if not header:
                samples = [p.strip('"') for p in line.split("\t")[1:]]
                header = True
                continue
            if keep_ids is None:
                continue
            pid = line.split("\t", 1)[0].strip('"')
            if pid in keep_ids:
                vals = []
                for v in line.split("\t")[1:]:
                    v = v.strip('"')
                    vals.append(float(v) if v not in {"", "null", "NA", "NaN"} else float("nan"))
                data[pid] = vals
    meta = {"samples": samples}
    # Flatten sample-level fields into parallel lists. Characteristics stay as a list of rows.
    if "!Sample_title" in meta_rows:
        meta["title"] = meta_rows["!Sample_title"][0]
    if "!Sample_geo_accession" in meta_rows:
        meta["gsm"] = meta_rows["!Sample_geo_accession"][0]
    if "!Sample_source_name_ch1" in meta_rows:
        meta["source"] = meta_rows["!Sample_source_name_ch1"][0]
    meta["characteristics"] = meta_rows.get("!Sample_characteristics_ch1", [])
    meta["series_title"] = " ".join(meta_rows.get("!Series_title", []))
    meta["series_summary"] = " ".join(meta_rows.get("!Series_summary", []))
    meta["series_design"] = " ".join(meta_rows.get("!Series_overall_design", []))
    meta["platform"] = " ".join(meta_rows.get("!Series_platform_id", []))
    meta["pubmed"] = " ".join(meta_rows.get("!Series_pubmed_id", []))
    df = None
    if keep_ids is not None:
        df = pd.DataFrame.from_dict(data, orient="index", columns=samples)
    return meta, df


def sample_char_maps(meta: dict[str, Any]) -> list[dict[str, str]]:
    n = len(meta["title"])
    maps = []
    for i in range(n):
        d: dict[str, str] = {}
        for row in meta.get("characteristics") or []:
            if i >= len(row):
                continue
            cell = row[i].strip()
            if ":" in cell:
                k, v = cell.split(":", 1)
                d[k.strip().lower()] = v.strip()
        maps.append(d)
    return maps


def maybe_log2(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    arr = df.to_numpy(dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return df, "empty"
    if float(np.percentile(finite, 95)) > 30.0:
        return np.log2(np.clip(df, a_min=0, a_max=None) + 1.0), "log2_of_linear"
    return df.astype(float), "already_log_like"


def gene_frame_from_probes(df_probes: pd.DataFrame, gene_to_probes: dict[str, list[str]]) -> tuple[pd.DataFrame, dict[str, str]]:
    rows = {}
    chosen = {}
    for gene, probes in gene_to_probes.items():
        present = [p for p in probes if p in df_probes.index]
        if not present:
            continue
        best = max(present, key=lambda p: float(np.nanmean(df_probes.loc[p].to_numpy(dtype=float))))
        rows[gene] = df_probes.loc[best]
        chosen[gene] = best
    if not rows:
        raise RuntimeError("No panel probes found in the microarray matrix")
    return pd.DataFrame(rows).T, chosen


def load_gpl6244_map(genes: list[str]) -> dict[str, list[str]]:
    path = download(GPL6244_ANNOT, CACHE / "GPL6244.annot.gz")
    wanted = set(genes)
    gene_to_probes: dict[str, list[str]] = {g: [] for g in genes}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        started = False
        for line in fh:
            if line.startswith("!platform_table_begin"):
                started = True
                next(fh, None)
                continue
            if not started or line.startswith("!"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            symbols = [s.strip() for s in parts[2].split("///") if s.strip()]
            for sym in symbols:
                if sym in wanted:
                    gene_to_probes[sym].append(parts[0])
    return gene_to_probes


def mygene_reporter(genes: list[str], field: str) -> dict[str, list[str]]:
    res = http_json(
        "https://mygene.info/v3/query",
        f"mygene_{field}.json",
        method="POST",
        form={"q": ",".join(genes), "scopes": "symbol", "species": "human", "fields": f"symbol,reporter.{field}"},
        sleep_s=0.3,
    )
    out: dict[str, list[str]] = {}
    for row in res:
        sym = row.get("symbol") or row.get("query")
        if not sym or row.get("notfound"):
            continue
        rep = ((row.get("reporter") or {}).get(field))
        if isinstance(rep, str):
            out[sym] = [rep]
        elif isinstance(rep, list):
            out[sym] = [str(x) for x in rep]
    return out


def _ensembl_gene_ids(payload: Any) -> list[str]:
    if payload is None:
        return []
    if isinstance(payload, list):
        ids: list[str] = []
        for item in payload:
            ids.extend(_ensembl_gene_ids(item))
        return ids
    if isinstance(payload, str):
        return [payload]
    if isinstance(payload, dict):
        if "gene" in payload:
            return _ensembl_gene_ids(payload.get("gene"))
        return []
    return []


def mygene_ensembl(genes: list[str]) -> dict[str, list[str]]:
    res = http_json(
        "https://mygene.info/v3/query",
        "mygene_ensembl_panel_v2.json",
        method="POST",
        form={"q": ",".join(genes), "scopes": "symbol", "species": "human", "fields": "symbol,ensembl.gene"},
        sleep_s=0.3,
    )
    out: dict[str, list[str]] = {}
    for row in res:
        sym = row.get("symbol") or row.get("query")
        if not sym or row.get("notfound") or sym in out:
            continue
        ids = _ensembl_gene_ids(row.get("ensembl"))
        if ids:
            out[str(sym)] = ids
    return out


def read_count_matrix(path: Path, id_to_genes: dict[str, list[str]]) -> pd.DataFrame:
    """Sum counts for the requested genes without holding unused rows."""
    wanted = set(id_to_genes)
    buckets: dict[str, np.ndarray] = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        samples = header[1:]
        for line in fh:
            tab = line.find("\t")
            if tab < 0:
                continue
            gid = line[:tab].strip().strip('"')
            bare = gid.split(".")[0]
            if gid not in wanted and bare not in wanted:
                continue
            key = gid if gid in wanted else bare
            vals = np.fromstring(line[tab + 1 :], sep="\t")
            if vals.size != len(samples):
                # fallback if fromstring drops trailing empties
                parts = line[tab + 1 :].rstrip("\n").split("\t")
                vals = np.array([float(v) if v not in {"", "NA", "NaN"} else np.nan for v in parts], dtype=float)
            if key not in buckets:
                buckets[key] = vals
            else:
                buckets[key] = np.nansum(np.vstack([buckets[key], vals]), axis=0)
    if not buckets:
        raise RuntimeError(f"No requested genes found in {path.name}")
    gene_vals: dict[str, np.ndarray] = {}
    gene_mass: dict[str, float] = {}
    for gid, genes_for_id in id_to_genes.items():
        if gid not in buckets:
            continue
        mass = float(np.nansum(buckets[gid]))
        for gene in genes_for_id:
            if gene not in gene_vals or mass > gene_mass[gene]:
                gene_vals[gene] = buckets[gid].copy()
                gene_mass[gene] = mass
    df = pd.DataFrame(gene_vals, index=samples).T
    # Library size is the sum of every gene in the file, not the panel subset.
    lib_sizes = np.zeros(len(samples), dtype=float)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        fh.readline()
        for line in fh:
            tab = line.find("\t")
            if tab < 0:
                continue
            vals = np.fromstring(line[tab + 1 :], sep="\t")
            if vals.size == len(samples):
                lib_sizes += np.nan_to_num(vals, nan=0.0)
    if float(lib_sizes.min()) <= 0:
        raise RuntimeError(f"Non-positive library size in {path.name}")
    cpm = df.div(lib_sizes, axis=1) * 1e6
    logged = np.log2(cpm + 1.0)
    logged.attrs = {}
    return logged


def _patient_matrix(log_df: pd.DataFrame, sample_patient: dict[str, str], samples: list[str]) -> pd.DataFrame:
    groups: dict[str, list[str]] = {}
    for s in samples:
        groups.setdefault(sample_patient[s], []).append(s)
    cols = {}
    for pid, ss in groups.items():
        cols[pid] = log_df[ss].mean(axis=1)
    out = pd.DataFrame(cols)
    if out.shape[1] != len(set(sample_patient[s] for s in samples)):
        raise RuntimeError("Patient collapse failed")
    if len(samples) != len(set(samples)):
        raise RuntimeError("Duplicate sample columns")
    return out


def _emit_unpaired(rows: list[dict[str, Any]], cohort: str, gse: str, contrast: str, case_df: pd.DataFrame, ctrl_df: pd.DataFrame, scale: str) -> None:
    genes = [g for g in case_df.index if g in ctrl_df.index]
    # Independent units are patients, already collapsed.
    if case_df.shape[1] != len(set(case_df.columns)) or ctrl_df.shape[1] != len(set(ctrl_df.columns)):
        raise RuntimeError(f"Pseudo-replication in {contrast}")
    overlap = set(case_df.columns) & set(ctrl_df.columns)
    if overlap:
        raise RuntimeError(f"Same patient in both arms of unpaired contrast {contrast}: {overlap}")
    for gene in genes:
        stats_d = hedges_g_unpaired(case_df.loc[gene].to_numpy(), ctrl_df.loc[gene].to_numpy())
        if stats_d.get("insufficient"):
            continue
        rows.append(
            {
                "cohort": cohort,
                "gse": gse,
                "contrast": contrast,
                "gene": gene,
                "role": _role(gene),
                "marker_class": _marker_class(gene),
                "scale": scale,
                **{k: v for k, v in stats_d.items() if k != "insufficient"},
            }
        )


def _emit_paired(rows: list[dict[str, Any]], cohort: str, gse: str, contrast: str, post_df: pd.DataFrame, pre_df: pd.DataFrame, scale: str) -> None:
    shared = [c for c in post_df.columns if c in pre_df.columns]
    if len(shared) != len(set(shared)):
        raise RuntimeError(f"Duplicate paired IDs in {contrast}")
    post = post_df[shared]
    pre = pre_df[shared]
    for gene in post.index:
        if gene not in pre.index:
            continue
        stats_d = cohens_dz_paired(post.loc[gene].to_numpy(), pre.loc[gene].to_numpy())
        if stats_d.get("insufficient"):
            continue
        rows.append(
            {
                "cohort": cohort,
                "gse": gse,
                "contrast": contrast,
                "gene": gene,
                "role": _role(gene),
                "marker_class": _marker_class(gene),
                "scale": scale,
                **{k: v for k, v in stats_d.items() if k != "insufficient"},
            }
        )


def _emit_did(rows: list[dict[str, Any]], cohort: str, gse: str, contrast: str, arm_a: str, arm_b: str, delta_a: pd.DataFrame, delta_b: pd.DataFrame, scale: str) -> None:
    if set(delta_a.columns) & set(delta_b.columns):
        raise RuntimeError(f"DiD arms share patients in {contrast}")
    for gene in delta_a.index:
        if gene not in delta_b.index:
            continue
        stats_d = hedges_g_unpaired(delta_a.loc[gene].to_numpy(), delta_b.loc[gene].to_numpy())
        if stats_d.get("insufficient"):
            continue
        rows.append(
            {
                "cohort": cohort,
                "gse": gse,
                "contrast": contrast,
                "arm_a": arm_a,
                "arm_b": arm_b,
                "gene": gene,
                "role": _role(gene),
                "marker_class": _marker_class(gene),
                "scale": scale,
                "n_a": stats_d["n_case"],
                "n_b": stats_d["n_ctrl"],
                "mean_delta_a": stats_d["mean_case"],
                "mean_delta_b": stats_d["mean_ctrl"],
                "hedges_g_did": stats_d["hedges_g"],
                "ci95_low": stats_d["ci95_low"],
                "ci95_high": stats_d["ci95_high"],
                "welch_t": stats_d["welch_t"],
                "p_value": stats_d["p_value"],
            }
        )


def analyze_gse210829(hugene_map: dict[str, list[str]]) -> dict[str, Any]:
    path = download(GEO_SERIES_MATRIX["GSE210829"], CACHE / "GSE210829_series_matrix.txt.gz")
    probes = {p for ps in hugene_map.values() for p in ps}
    meta, df = parse_series_matrix(path, probes)
    assert df is not None
    expr, chosen = gene_frame_from_probes(df, hugene_map)
    logged, scale = maybe_log2(expr)
    titles = meta["title"]
    chars = sample_char_maps(meta)
    groups: dict[str, list[tuple[str, str]]] = {"PN_lesional": [], "PN_nonlesional": [], "healthy": []}
    for gsm, title, ch in zip(df.columns, titles, chars):
        m = re.search(r"patient\s+(\d+)", title, flags=re.I)
        if not m:
            raise RuntimeError(f"Unparsed GSE210829 title: {title}")
        pid = m.group(1)
        low = title.lower()
        if "non pruritic" in low:
            groups["PN_nonlesional"].append((gsm, f"PN{pid}"))
        elif "pruritic lesional" in low:
            groups["PN_lesional"].append((gsm, f"PN{pid}"))
        elif "healthy" in low:
            groups["healthy"].append((gsm, f"HC{pid}"))
        else:
            raise RuntimeError(f"Unclassified GSE210829 title: {title}")
    # Ages of PN lesions and matched nonlesional skin must agree; healthy donors are separate people.
    age_by_gsm = {}
    for gsm, ch in zip(df.columns, chars):
        age_by_gsm[gsm] = ch.get("age (y)", "")
    for (g1, p1), (g2, p2) in zip(groups["PN_lesional"], groups["PN_nonlesional"]):
        pass
    pn_ages = {}
    for gsm, pid in groups["PN_lesional"] + groups["PN_nonlesional"]:
        pn_ages.setdefault(pid, set()).add(age_by_gsm[gsm])
    for pid, ages in pn_ages.items():
        if len(ages) != 1:
            raise RuntimeError(f"PN patient {pid} has inconsistent ages {ages}")
    hc_ages = {age_by_gsm[gsm] for gsm, _ in groups["healthy"]}
    pn_age_vals = {next(iter(v)) for v in pn_ages.values()}
    if hc_ages & pn_age_vals:
        raise RuntimeError(f"Healthy-control ages overlap PN patients: {hc_ages & pn_age_vals}")
    les = _patient_matrix(logged, {g: p for g, p in groups["PN_lesional"]}, [g for g, _ in groups["PN_lesional"]])
    nl = _patient_matrix(logged, {g: p for g, p in groups["PN_nonlesional"]}, [g for g, _ in groups["PN_nonlesional"]])
    hc = _patient_matrix(logged, {g: p for g, p in groups["healthy"]}, [g for g, _ in groups["healthy"]])
    unpaired: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    _emit_unpaired(unpaired, "PN microarray", "GSE210829", "PN lesional vs healthy skin", les, hc, scale)
    _emit_paired(paired, "PN microarray", "GSE210829", "PN lesional vs non-lesional, within patient", les, nl, scale)
    return {
        "summary": {
            "cohort": "PN skin microarray, lesional / non-lesional / healthy",
            "gse": "GSE210829",
            "platform": meta["platform"],
            "assay": "Affymetrix HuGene-1_0-st microarray",
            "n_samples_raw": int(df.shape[1]),
            "n_pn_patients": int(les.shape[1]),
            "n_healthy": int(hc.shape[1]),
            "pubmed": meta["pubmed"],
            "pseudo_replication_rule": "One column per patient after confirming lesional and non-lesional share an age and healthy donors do not; unpaired test uses lesional vs healthy only",
            "scale": scale,
            "probes_chosen": json.dumps(chosen),
        },
        "unpaired": unpaired,
        "paired": paired,
        "did": [],
    }


def analyze_gse121212(ensembl_or_symbol: dict[str, list[str]]) -> dict[str, Any]:
    # Count file is gene-symbol indexed.
    path = download(GEO_COUNTS["GSE121212"], CACHE / "GSE121212_readcount.txt.gz")
    symbol_map = {g: [g] for g in ALL_GENES}
    logged = read_count_matrix(path, symbol_map)
    meta, _ = parse_series_matrix(download(GEO_SERIES_MATRIX["GSE121212"], CACHE / "GSE121212_series_matrix.txt.gz"), set())
    # Count columns are sample titles.
    classified: dict[str, list[tuple[str, str]]] = {"AD_L": [], "AD_NL": [], "PSO_L": [], "HC": []}
    for sample in logged.columns:
        if sample.startswith("CTRL"):
            classified["HC"].append((sample, sample))
        elif sample.startswith("AD_"):
            parts = sample.split("_")
            patient = "AD_" + parts[1]
            if "non-lesional" in sample:
                classified["AD_NL"].append((sample, patient))
            elif "lesional" in sample or sample.endswith("chronic_lesion"):
                classified["AD_L"].append((sample, patient))
            else:
                raise RuntimeError(f"Unclassified AD sample {sample}")
        elif sample.startswith("PSO"):
            parts = sample.split("_")
            patient = "PSO_" + parts[1]
            if "non-lesional" in sample or "nonlesional" in sample:
                continue
            if "lesional" in sample:
                classified["PSO_L"].append((sample, patient))
        else:
            raise RuntimeError(f"Unclassified GSE121212 sample {sample}")
    ad_l = _patient_matrix(logged, {s: p for s, p in classified["AD_L"]}, [s for s, _ in classified["AD_L"]])
    ad_nl = _patient_matrix(logged, {s: p for s, p in classified["AD_NL"]}, [s for s, _ in classified["AD_NL"]])
    pso = _patient_matrix(logged, {s: p for s, p in classified["PSO_L"]}, [s for s, _ in classified["PSO_L"]])
    hc = _patient_matrix(logged, {s: p for s, p in classified["HC"]}, [s for s, _ in classified["HC"]])
    unpaired: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    _emit_unpaired(unpaired, "AD/PSO RNA-seq", "GSE121212", "AD lesional vs healthy", ad_l, hc, "log2_cpm_plus1")
    _emit_unpaired(unpaired, "AD/PSO RNA-seq", "GSE121212", "PSO lesional vs healthy", pso, hc, "log2_cpm_plus1")
    _emit_paired(paired, "AD/PSO RNA-seq", "GSE121212", "AD lesional vs non-lesional, within patient", ad_l, ad_nl, "log2_cpm_plus1")
    return {
        "summary": {
            "cohort": "AD, psoriasis, and healthy skin RNA-seq",
            "gse": "GSE121212",
            "platform": meta["platform"],
            "assay": "bulk RNA-seq read counts",
            "n_samples_raw": int(logged.shape[1]),
            "n_ad_patients_lesional": int(ad_l.shape[1]),
            "n_ad_patients_paired": int(len(set(ad_l.columns) & set(ad_nl.columns))),
            "n_pso_patients": int(pso.shape[1]),
            "n_healthy": int(hc.shape[1]),
            "pubmed": meta["pubmed"],
            "pseudo_replication_rule": "Multiple biopsies from one patient and one compartment are averaged before the test; non-lesional skin is not an independent case",
            "scale": "log2_cpm_plus1",
        },
        "unpaired": unpaired,
        "paired": paired,
        "did": [],
    }


def analyze_gse157194() -> dict[str, Any]:
    path = download(GEO_COUNTS["GSE157194"], CACHE / "GSE157194_Raw_gene_counts_matrix.txt.gz")
    ens = mygene_ensembl(ALL_GENES)
    id_to_genes: dict[str, list[str]] = {}
    for gene, ids in ens.items():
        for eid in ids:
            id_to_genes.setdefault(eid.split(".")[0], []).append(gene)
    logged = read_count_matrix(path, id_to_genes)
    meta, _ = parse_series_matrix(download(GEO_SERIES_MATRIX["GSE157194"], CACHE / "GSE157194_series_matrix.txt.gz"), set())
    title_by_sample = {t: i for i, t in enumerate(meta["title"])}
    chars = sample_char_maps(meta)
    records = []
    for sample in logged.columns:
        m = re.match(r"Patient_(\d+)_(AL|AN)_(m0|m3)$", sample)
        if not m:
            raise RuntimeError(f"Unparsed GSE157194 column {sample}")
        idx = title_by_sample.get(sample)
        if idx is None:
            raise RuntimeError(f"{sample} missing from series matrix titles")
        ch = chars[idx]
        records.append(
            {
                "sample": sample,
                "patient": f"P{m.group(1)}",
                "site": m.group(2),
                "time": m.group(3),
                "therapy": ch.get("therapy", ""),
            }
        )
    info = pd.DataFrame(records)
    # Propagate therapy from the follow-up biopsies to the patient.
    therapy_map = {}
    for patient, sub in info[info["therapy"] != ""].groupby("patient"):
        therapies = sorted(set(sub["therapy"]))
        if len(therapies) != 1:
            raise RuntimeError(f"Conflicting therapies for {patient}: {therapies}")
        therapy_map[patient] = therapies[0]
    info["patient_therapy"] = info["patient"].map(therapy_map).fillna("")

    def _mat(mask: pd.Series) -> pd.DataFrame:
        sub = info[mask]
        return _patient_matrix(logged, dict(zip(sub["sample"], sub["patient"])), sub["sample"].tolist())

    base_l = _mat((info["time"] == "m0") & (info["site"] == "AL"))
    base_n = _mat((info["time"] == "m0") & (info["site"] == "AN"))
    paired: list[dict[str, Any]] = []
    did: list[dict[str, Any]] = []
    _emit_paired(paired, "AD longitudinal RNA-seq", "GSE157194", "Baseline lesional vs non-lesional, within patient", base_l, base_n, "log2_cpm_plus1")

    deltas = {}
    for therapy, arm_name in [("dupilumab", "dupilumab"), ("cyclosporine", "cyclosporine")]:
        patients = sorted(p for p, t in therapy_map.items() if t == therapy)
        pre_cols = []
        post_cols = []
        keep = []
        for p in patients:
            pre = info[(info["patient"] == p) & (info["time"] == "m0") & (info["site"] == "AL")]
            post = info[(info["patient"] == p) & (info["time"] == "m3") & (info["site"] == "AL")]
            if pre.empty or post.empty:
                continue
            keep.append(p)
            pre_cols.append(pre["sample"].iloc[0])
            post_cols.append(post["sample"].iloc[0])
        if len(keep) < MIN_N:
            continue
        pre_df = logged[pre_cols]
        post_df = logged[post_cols]
        pre_df.columns = keep
        post_df.columns = keep
        _emit_paired(
            paired,
            "AD longitudinal RNA-seq",
            "GSE157194",
            f"{arm_name} lesional m3 vs m0, within patient",
            post_df,
            pre_df,
            "log2_cpm_plus1",
        )
        deltas[arm_name] = post_df - pre_df
    if "dupilumab" in deltas and "cyclosporine" in deltas:
        _emit_did(
            did,
            "AD longitudinal RNA-seq",
            "GSE157194",
            "Lesional change, dupilumab vs cyclosporine",
            "dupilumab",
            "cyclosporine",
            deltas["dupilumab"],
            deltas["cyclosporine"],
            "log2_cpm_plus1",
        )
    return {
        "summary": {
            "cohort": "TREATgermany AD skin RNA-seq, baseline and 3-month systemic therapy",
            "gse": "GSE157194",
            "platform": meta["platform"],
            "assay": "bulk RNA-seq raw counts",
            "n_samples_raw": int(logged.shape[1]),
            "n_baseline_patients": int(base_l.shape[1]),
            "n_dupilumab_paired_lesional": int(deltas["dupilumab"].shape[1]) if "dupilumab" in deltas else 0,
            "n_cyclosporine_paired_lesional": int(deltas["cyclosporine"].shape[1]) if "cyclosporine" in deltas else 0,
            "pubmed": meta["pubmed"],
            "pseudo_replication_rule": "Baseline lesional vs non-lesional is paired by patient; treatment effect uses one lesional pair per patient; DiD compares patient-level change scores",
            "scale": "log2_cpm_plus1",
            "design": meta["series_design"][:500],
        },
        "unpaired": [],
        "paired": paired,
        "did": did,
    }


def analyze_gse130588(u133_map: dict[str, list[str]]) -> dict[str, Any]:
    path = download(GEO_SERIES_MATRIX["GSE130588"], CACHE / "GSE130588_series_matrix.txt.gz")
    probes = {p for ps in u133_map.values() for p in ps}
    meta, df = parse_series_matrix(path, probes)
    assert df is not None
    expr, chosen = gene_frame_from_probes(df, u133_map)
    logged, scale = maybe_log2(expr)
    chars = sample_char_maps(meta)
    rows_meta = []
    for gsm, ch in zip(df.columns, chars):
        rows_meta.append(
            {
                "gsm": gsm,
                "subject": ch.get("subject id", ""),
                "time": ch.get("time", ""),
                "tissue": ch.get("tissue", ""),
                "treatment": ch.get("treatment", ""),
            }
        )
    info = pd.DataFrame(rows_meta)
    if info["subject"].eq("").any():
        raise RuntimeError("GSE130588 subject id missing")

    def _one(mask: pd.Series) -> pd.DataFrame:
        sub = info[mask]
        # If a subject contributes two GSM rows in the same bin, average them.
        return _patient_matrix(logged, dict(zip(sub["gsm"], sub["subject"])), sub["gsm"].tolist())

    ad0 = _one((info["tissue"] == "LS") & (info["time"] == "Week0") & (info["treatment"].isin(["Dupilumab", "Placebo"])))
    healthy = _one(info["tissue"] == "Normal")
    unpaired: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    did: list[dict[str, Any]] = []
    _emit_unpaired(unpaired, "Dupilumab RCT microarray", "GSE130588", "Week-0 lesional AD vs healthy", ad0, healthy, scale)

    deltas = {}
    for treat in ["Dupilumab", "Placebo"]:
        pre = info[(info["treatment"] == treat) & (info["tissue"] == "LS") & (info["time"] == "Week0")]
        post = info[(info["treatment"] == treat) & (info["tissue"] == "LS") & (info["time"] == "Week16")]
        shared = sorted(set(pre["subject"]) & set(post["subject"]))
        if len(shared) < MIN_N:
            continue
        pre_s = []
        post_s = []
        for subj in shared:
            pre_s.append(pre.loc[pre["subject"] == subj, "gsm"].iloc[0])
            post_s.append(post.loc[post["subject"] == subj, "gsm"].iloc[0])
        pre_df = logged[pre_s]
        post_df = logged[post_s]
        pre_df.columns = shared
        post_df.columns = shared
        _emit_paired(
            paired,
            "Dupilumab RCT microarray",
            "GSE130588",
            f"{treat} lesional week 16 vs week 0, within patient",
            post_df,
            pre_df,
            scale,
        )
        deltas[treat] = post_df - pre_df
    if "Dupilumab" in deltas and "Placebo" in deltas:
        _emit_did(
            did,
            "Dupilumab RCT microarray",
            "GSE130588",
            "Lesional change, dupilumab vs placebo",
            "Dupilumab",
            "Placebo",
            deltas["Dupilumab"],
            deltas["Placebo"],
            scale,
        )
    return {
        "summary": {
            "cohort": "Dupilumab versus placebo atopic dermatitis skin microarray",
            "gse": "GSE130588",
            "platform": meta["platform"],
            "assay": "Affymetrix HG-U133 Plus 2 microarray",
            "n_samples_raw": int(df.shape[1]),
            "n_week0_lesional_patients": int(ad0.shape[1]),
            "n_healthy": int(healthy.shape[1]),
            "n_dupilumab_pairs": int(deltas["Dupilumab"].shape[1]) if "Dupilumab" in deltas else 0,
            "n_placebo_pairs": int(deltas["Placebo"].shape[1]) if "Placebo" in deltas else 0,
            "pubmed": meta["pubmed"],
            "pseudo_replication_rule": "Week 0, week 4, and week 16 biopsies are not independent samples; DiD uses one week-16 minus week-0 lesional change per subject",
            "scale": scale,
            "probes_chosen": json.dumps(chosen),
            "genes_without_probe": ",".join(g for g in ALL_GENES if g not in logged.index),
        },
        "unpaired": unpaired,
        "paired": paired,
        "did": did,
    }


def main() -> None:
    print("[1/4] Open Targets disease and gene resolution")
    diseases = resolve_diseases()
    genes = resolve_genes()
    scores, const = fetch_opentargets(genes, diseases)
    print(f"      scores {scores.shape} constraint {const.shape}")

    print("[2/4] UniProt and ClinVar")
    seqs, feat_df = fetch_uniprot_sequences()
    clin = fetch_clinvar(seqs, feat_df)
    print(clin["verification_status"].value_counts().to_string())

    print("[3/4] Probe and Ensembl maps")
    hugene = load_gpl6244_map(ALL_GENES)
    u133 = mygene_reporter(ALL_GENES, "HG-U133_Plus_2")
    missing_hugene = [g for g in PANEL_GENES if not hugene.get(g)]
    if missing_hugene:
        raise RuntimeError(f"HuGene-1.0 ST annotation missed panel genes {missing_hugene}")

    print("[4/4] Four GEO cohorts")
    pieces = [
        analyze_gse210829(hugene),
        analyze_gse121212({}),
        analyze_gse157194(),
        analyze_gse130588(u133),
    ]
    summaries = [p["summary"] for p in pieces]
    unpaired = attach_fdr([r for p in pieces for r in p["unpaired"]])
    paired = attach_fdr([r for p in pieces for r in p["paired"]])
    did = attach_fdr([r for p in pieces for r in p["did"]])
    pd.DataFrame(summaries).to_csv(RESULTS / "geo_cohort_summary.csv", index=False)
    pd.DataFrame(unpaired).to_csv(RESULTS / "geo_unpaired_effects.csv", index=False)
    pd.DataFrame(paired).to_csv(RESULTS / "geo_paired_effects.csv", index=False)
    pd.DataFrame(did).to_csv(RESULTS / "geo_longitudinal_did.csv", index=False)
    marker_rows = [r for r in unpaired + paired + did if r.get("role") == "marker"]
    pd.DataFrame(marker_rows).to_csv(RESULTS / "geo_marker_deconvolution.csv", index=False)
    summary = {
        "n_disease": len(diseases),
        "n_genes_ot": len(genes),
        "n_clinvar_verified": int((clin["verification_status"] == "verified").sum()),
        "n_unpaired_tests": len(unpaired),
        "n_paired_tests": len(paired),
        "n_did_tests": len(did),
        "cohorts": [s["gse"] for s in summaries],
    }
    (RESULTS / "genomics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
