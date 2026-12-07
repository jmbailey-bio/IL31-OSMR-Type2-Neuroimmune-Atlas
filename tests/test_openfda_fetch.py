"""Offline tests for OpenFDA fetch, Fisher intervals, query alignment, and deduplication."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import math
import sys
import urllib.error
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("openfda_mod", ROOT / "scripts" / "02_openfda_faers_ddi_and_labels.py")
assert _spec is not None and _spec.loader is not None
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


class _DummyResp:
    def __init__(self, payload: object) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_DummyResp":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _http_err(code: int, body: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url="https://api.fda.gov/drug/event.json?search=test", code=code, msg=f"HTTP {code}", hdrs={}, fp=io.BytesIO(body.encode("utf-8")))


def test_01_valid_payload_returns_dict(tmp_path: Path) -> None:
    payload = {"meta": {"results": {"total": 2}}, "results": [{"id": 1}, {"id": 2}]}
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp(payload)):
        out = mod.fetch_json("https://api.fda.gov/drug/event.json?search=ok", cache_dir=tmp_path, min_sleep_s=0)
    assert out["meta"]["results"]["total"] == 2


def test_02_http_404_not_found_no_matches_returns_zero(tmp_path: Path) -> None:
    err = _http_err(404, json.dumps({"error": {"code": "NOT_FOUND", "message": "No matches found!"}}))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        out = mod.fetch_json("https://api.fda.gov/drug/event.json?search=empty", cache_dir=tmp_path, min_sleep_s=0)
    assert out["meta"]["results"]["total"] == 0 and out["_openfda_not_found"] is True


def test_03_http_404_endpoint_not_found_raises() -> None:
    err = _http_err(404, json.dumps({"error": {"code": "ENDPOINT_NOT_FOUND", "message": "No such endpoint"}}))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(RuntimeError, match="ENDPOINT_NOT_FOUND"):
            mod.fetch_json("https://api.fda.gov/drug/bad.json", min_sleep_s=0)


def test_04_http_404_unparseable_body_raises() -> None:
    err = _http_err(404, "<html>404 Not Found</html>")
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(RuntimeError, match="unparseable"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_05_http_503_with_not_found_body_raises_not_zero() -> None:
    err = _http_err(503, json.dumps({"error": {"code": "NOT_FOUND", "message": "No matches found!"}}))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(RuntimeError, match="HTTP 503"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", retries=0, min_sleep_s=0)


def test_06_meta_null_raises() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"meta": None, "results": []})):
        with pytest.raises(RuntimeError, match="meta"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_07_results_null_raises() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"meta": {"results": {"total": 0}}, "results": None})):
        with pytest.raises(RuntimeError, match="results"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_08_list_root_payload_raises() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp([{"id": 1}])):
        with pytest.raises(RuntimeError, match="non-dict"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_09_bool_total_rejected() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"meta": {"results": {"total": True}}, "results": []})):
        with pytest.raises(RuntimeError, match="invalid meta.results.total"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_10_negative_total_rejected() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"meta": {"results": {"total": -5}}, "results": []})):
        with pytest.raises(RuntimeError, match="invalid meta.results.total"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_11_top_level_error_object_in_200_rejected() -> None:
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp({"error": {"code": "BAD_REQUEST", "message": "oops"}})):
        with pytest.raises(RuntimeError, match="error object"):
            mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", min_sleep_s=0)


def test_12_retries_exhausted_raises() -> None:
    err = _http_err(429, "rate limit")
    with mock.patch("urllib.request.urlopen", side_effect=[err, err]):
        with mock.patch("time.sleep", return_value=None):
            with pytest.raises(RuntimeError, match="HTTP 429"):
                mod.fetch_json("https://api.fda.gov/drug/event.json?search=x", retries=1, min_sleep_s=0)


def test_13_pagination_truncation_100_of_125_raises_and_does_not_cache(tmp_path: Path) -> None:
    cache_file = tmp_path / "trunc.json"
    p1 = {"meta": {"results": {"total": 125}}, "results": [{"safetyreportid": str(i)} for i in range(100)]}
    p2 = {"meta": {"results": {"total": 125}}, "results": []}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        with pytest.raises(RuntimeError, match="truncated"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=100, min_sleep_s=0)
    assert not cache_file.exists()


def test_14_pagination_125_multipage_completes_and_caches(tmp_path: Path) -> None:
    cache_file = tmp_path / "full125.json"
    p1 = {"meta": {"results": {"total": 125}}, "results": [{"safetyreportid": str(i)} for i in range(100)]}
    p2 = {"meta": {"results": {"total": 125}}, "results": [{"safetyreportid": str(i)} for i in range(100, 125)]}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        recs = mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=100, min_sleep_s=0)
    assert len(recs) == 125 and cache_file.exists()


def test_15_pagination_exceeding_max_records_raises() -> None:
    p1 = {"meta": {"results": {"total": 30000}}, "results": [{"id": 1}]}
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp(p1)):
        with pytest.raises(RuntimeError, match="exceeds max_records"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", max_records=25000, min_sleep_s=0)


def test_16_safe_fisher_zero_zero_returns_nan() -> None:
    res = mod.safe_fisher_2x2(0, 100, 0, 200)
    assert math.isnan(res["or_reported"]) and math.isnan(res["proportion_ratio"])
    assert res["or_method"] == "undefined_zero_margin"


def test_17_safe_fisher_zero_exposed_reports_exact_zero_and_upper_bound() -> None:
    res = mod.safe_fisher_2x2(0, 500, 25, 475)
    assert res["or_raw"] == 0.0 and res["or_reported"] == 0.0
    assert res["ci95_low"] == 0.0 and 0.0 < res["ci95_high"] < 0.25
    assert res["or_method"] == "exact_conditional_zero_exposed" and res["fisher_p"] < 1e-6


def test_18_safe_fisher_zero_unexposed_reports_exact_inf_and_lower_bound() -> None:
    res = mod.safe_fisher_2x2(15, 485, 0, 500)
    assert math.isinf(res["or_reported"]) and res["ci95_low"] > 3.0 and math.isinf(res["ci95_high"])
    assert res["or_method"] == "exact_conditional_zero_comparator" and res["fisher_p"] < 1e-4


def test_19_record_projector_shrinks_pages_without_truncation(tmp_path: Path) -> None:
    cache_file = tmp_path / "proj.json"
    p1 = {"meta": {"results": {"total": 3}}, "results": [{"safetyreportid": "1", "junk": "x" * 40}, {"safetyreportid": "2", "junk": "y"}]}
    p2 = {"meta": {"results": {"total": 3}}, "results": [{"safetyreportid": "3", "junk": "z"}]}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        recs = mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=2, min_sleep_s=0, record_projector=lambda r: {"safetyreportid": r["safetyreportid"]})
    assert [r["safetyreportid"] for r in recs] == ["1", "2", "3"]
    assert all("junk" not in r for r in recs)


def test_20_gzip_http_404_not_found_returns_zero(tmp_path: Path) -> None:
    gz_body = gzip.compress(json.dumps({"error": {"code": "NOT_FOUND", "message": "No matches found!"}}).encode("utf-8"))
    err = urllib.error.HTTPError(url="https://api.fda.gov/drug/event.json?search=empty_gz", code=404, msg="HTTP 404", hdrs={}, fp=io.BytesIO(gz_body))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        out = mod.fetch_json("https://api.fda.gov/drug/event.json?search=empty_gz", cache_dir=tmp_path, min_sleep_s=0)
    assert out["_openfda_not_found"] is True


def test_21_pagination_duplicate_safetyreportid_rejected_and_not_cached(tmp_path: Path) -> None:
    cache_file = tmp_path / "dup_sid.json"
    p1 = {"meta": {"results": {"total": 4}}, "results": [{"safetyreportid": "10"}, {"safetyreportid": "11"}]}
    p2 = {"meta": {"results": {"total": 4}}, "results": [{"safetyreportid": "11"}, {"safetyreportid": "12"}]}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        with pytest.raises(RuntimeError, match="duplicate safetyreportid"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=2, min_sleep_s=0)
    assert not cache_file.exists()


def test_22_pagination_changing_total_mid_stream_rejected_and_not_cached(tmp_path: Path) -> None:
    cache_file = tmp_path / "drift_total.json"
    p1 = {"meta": {"results": {"total": 4}}, "results": [{"safetyreportid": "1"}, {"safetyreportid": "2"}]}
    p2 = {"meta": {"results": {"total": 5}}, "results": [{"safetyreportid": "3"}, {"safetyreportid": "4"}]}
    with mock.patch("urllib.request.urlopen", side_effect=[_DummyResp(p1), _DummyResp(p2)]):
        with pytest.raises(RuntimeError, match="changed mid-pagination"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=2, min_sleep_s=0)
    assert not cache_file.exists()


def test_23_total_zero_with_nonempty_results_rejected(tmp_path: Path) -> None:
    cache_file = tmp_path / "zero_nonempty.json"
    bad = {"meta": {"results": {"total": 0}}, "results": [{"safetyreportid": "1"}]}
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp(bad)):
        with pytest.raises(RuntimeError, match="total=0 with"):
            mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=10, min_sleep_s=0)
    assert not cache_file.exists()


def test_24_cache_bool_expected_total_rejected(tmp_path: Path) -> None:
    cache_file = tmp_path / "bool_cache.json"
    cache_file.write_text(json.dumps({"expected_total": True, "records": [{"safetyreportid": "stale"}]}), encoding="utf-8")
    live = {"meta": {"results": {"total": 2}}, "results": [{"safetyreportid": "fresh1"}, {"safetyreportid": "fresh2"}]}
    with mock.patch("urllib.request.urlopen", return_value=_DummyResp(live)):
        recs = mod.fetch_all_records("https://api.fda.gov/drug/event.json?search=x", cache_file=cache_file, page_size=10, min_sleep_s=0)
    assert [r["safetyreportid"] for r in recs] == ["fresh1", "fresh2"]


def test_25_safe_fisher_method_label_log_wald_ci_exact_fisher_p() -> None:
    res = mod.safe_fisher_2x2(10, 90, 20, 80)
    assert res["or_method"] == "sample_or_log_wald_ci_exact_fisher_p"
    assert res["ci95_low"] < res["or_reported"] < res["ci95_high"]


def test_26_systemic_ketoconazole_filter_and_query_alignment() -> None:
    topical = {"patient": {"drug": [{"medicinalproduct": "NIZORAL", "drugdosageform": "SHAMPOO", "drugadministrationroute": "061", "openfda": {"generic_name": ["KETOCONAZOLE"]}}]}}
    oral = {"patient": {"drug": [{"medicinalproduct": "KETOCONAZOLE", "drugdosageform": "TABLET", "drugadministrationroute": "048", "openfda": {"generic_name": ["KETOCONAZOLE"]}}]}}
    brand = {"patient": {"drug": [{"medicinalproduct": "NIZORAL", "drugdosageform": "TABLET", "drugadministrationroute": "048", "openfda": {}}]}}
    unspecified = {"patient": {"drug": [{"medicinalproduct": "NIZORAL", "openfda": {}}]}}
    assert mod._record_has_systemic_codrug(topical, ["KETOCONAZOLE"]) == (False, True)
    assert mod._record_has_systemic_codrug(oral, ["KETOCONAZOLE"]) == (True, False)
    assert mod._record_has_systemic_codrug(brand, ["KETOCONAZOLE"]) == (True, False)
    assert mod._record_has_systemic_codrug(unspecified, ["KETOCONAZOLE"]) == (False, True)
    expr = mod.build_ddi_codrug_expr(["KETOCONAZOLE", "CYCLOSPORINE"])
    assert 'patient.drug.medicinalproduct:"NIZORAL"' in expr
    assert "NIZORAL" not in mod.build_ddi_codrug_expr(["WARFARIN", "THEOPHYLLINE"])


def test_27_patient_cluster_dedup_pt_and_death_flag() -> None:
    dup = [
        {"occurcountry": "US", "seriousnessdeath": "1", "patient": {"patientonsetage": "70", "patientsex": "2", "reaction": [{"reactionmeddrapt": "PEMPHIGOID"}, {"reactionmeddrapt": "PRURITUS"}]}},
        {"occurcountry": "US", "seriousnessdeath": "1", "patient": {"patientonsetage": "70", "patientsex": "2", "reaction": [{"reactionmeddrapt": "PEMPHIGOID"}, {"reactionmeddrapt": "PRURITUS"}]}},
        {"occurcountry": "JP", "seriousnessdeath": "", "patient": {"patientonsetage": "40", "patientsex": "1", "reaction": [{"reactionmeddrapt": "HEADACHE"}]}},
    ]
    out_pt = mod._deduplicate_patient_clusters(dup, {"PEMPHIGOID"}, event_mode="pt_set")
    assert out_pt["n_clusters"] == 2 and out_pt["a_clusters"] == 1 and out_pt["n_collapsed"] == 1
    out_death = mod._deduplicate_patient_clusters(dup, set(), event_mode="death_flag")
    assert out_death["a_clusters"] == 1


def test_28_nemluvio_harmonization_and_disjoint_guard() -> None:
    rec = {"safetyreportid": "9001", "patient": {"drug": [{"medicinalproduct": "NEMLUVIO", "drugcharacterization": "1", "drugindication": "Prurigo nodularis", "openfda": {}}], "reaction": [{"reactionmeddrapt": "PRURITUS"}]}}
    assert mod._record_matches_drug(rec, "NEMOLIZUMAB") is True
    assert mod._record_matches_indication(rec, "NEMOLIZUMAB", mod.PN_INDICATIONS, "drug_entry_suspect_char1") is True
    with pytest.raises(RuntimeError, match="Non-disjoint cohort"):
        mod._run_pairwise_endpoints("TEST", "PN", "NEMOLIZUMAB", "DUPILUMAB", [rec], [rec], "drug_entry_indication", "20240812-20261231")


def test_29_ddi_query_covers_warfarin_theophylline_and_cyclosporine() -> None:
    expr = mod.build_ddi_codrug_expr(["WARFARIN", "THEOPHYLLINE", "CYCLOSPORINE"])
    for name in ("WARFARIN", "THEOPHYLLINE", "CYCLOSPORINE"):
        assert f'patient.drug.openfda.generic_name:"{name}"' in expr
        assert f'patient.drug.medicinalproduct:"{name}"' in expr
    rec = {"patient": {"drug": [{"medicinalproduct": "WARFARIN SODIUM", "openfda": {}}], "reaction": [{"reactionmeddrapt": "EPISTAXIS"}]}}
    assert mod._record_has_systemic_codrug(rec, ["WARFARIN"]) == (True, False)


def test_30_projector_preserves_ageunit_and_cluster_dedup_requires_matching_ageunit() -> None:
    raw = {"safetyreportid": "777", "occurcountry": "US", "patient": {"patientonsetage": "5", "patientonsetageunit": "801", "patientsex": "1", "reaction": [{"reactionmeddrapt": "ASTHMA"}], "drug": []}}
    slim = mod._project_lean_faers_record(raw)
    assert slim["patient"]["patientonsetageunit"] == "801"
    rec_yr = {"occurcountry": "US", "patient": {"patientonsetage": "5", "patientonsetageunit": "801", "patientsex": "1", "reaction": [{"reactionmeddrapt": "ASTHMA"}, {"reactionmeddrapt": "PRURITUS"}, {"reactionmeddrapt": "FATIGUE"}]}}
    rec_mo = {"occurcountry": "US", "patient": {"patientonsetage": "5", "patientonsetageunit": "802", "patientsex": "1", "reaction": [{"reactionmeddrapt": "ASTHMA"}, {"reactionmeddrapt": "PRURITUS"}, {"reactionmeddrapt": "FEVER"}]}}
    out_diff = mod._deduplicate_patient_clusters([rec_yr, rec_mo], {"ASTHMA"})
    assert out_diff["n_clusters"] == 2 and out_diff["n_collapsed"] == 0
    rec_yr2 = {"occurcountry": "US", "patient": {"patientonsetage": "5", "patientonsetageunit": "801", "patientsex": "1", "reaction": [{"reactionmeddrapt": "ASTHMA"}, {"reactionmeddrapt": "PRURITUS"}, {"reactionmeddrapt": "FEVER"}]}}
    out_same = mod._deduplicate_patient_clusters([rec_yr, rec_yr2], {"ASTHMA"})
    assert out_same["n_clusters"] == 1 and out_same["n_collapsed"] == 1


def test_31_label_regex_cyp450_live_vaccine_and_conjunctivitis() -> None:
    assert mod.LABEL_CYP450_RE.search("Monitor CYP450 substrates after initiation")
    assert mod.LABEL_LIVE_VACCINE_RE.search("Avoid use of live vaccines")
    assert mod.LABEL_CONJUNCTIVITIS_RE.search("conjunctivitis and keratitis")
    assert mod.LABEL_CYP450_RE.search("TNF-blocking agents only") is None


def test_32_query_cache_path_changes_with_query_string(tmp_path: Path) -> None:
    p1 = mod.build_query_cache_path("ddi", 'patient.drug.openfda.generic_name:"DUPILUMAB"', cache_dir=tmp_path)
    p2 = mod.build_query_cache_path("ddi", 'patient.drug.openfda.generic_name:"DUPILUMAB" OR patient.drug.medicinalproduct:"DUPIXENT"', cache_dir=tmp_path)
    again = mod.build_query_cache_path("ddi", 'patient.drug.openfda.generic_name:"DUPILUMAB"', cache_dir=tmp_path)
    assert p1 == again and p1 != p2 and mod.CACHE_SCHEMA_VERSION in p1.name


def test_33_harmonized_index_drug_expr_covers_generic_and_brand_aliases() -> None:
    for dk, aliases in mod.DRUG_MATCH_TOKENS.items():
        expr = mod.build_index_drug_expr(dk)
        assert f'patient.drug.openfda.generic_name:"{dk}"' in expr
        for alias in aliases:
            assert f'patient.drug.medicinalproduct:"{alias}"' in expr


def test_34_exact_indication_query_includes_prurigo_and_atopic_terms() -> None:
    pn = mod._ind_exact_query(mod.EXACT_PN_TERMS)
    ad = mod._ind_exact_query(mod.EXACT_AD_TERMS)
    assert 'patient.drug.drugindication.exact:"Prurigo nodularis"' in pn
    assert 'patient.drug.drugindication.exact:"Nodular prurigo"' in pn
    assert 'patient.drug.drugindication.exact:"Atopic dermatitis"' in ad
    assert 'patient.drug.drugindication.exact:"Dermatitis atopic"' in ad


def test_35_pure_pt_does_not_match_a_different_cluster_member() -> None:
    rec = {"serious": "1", "seriousnessdeath": "", "patient": {"reaction": [{"reactionmeddrapt": "Dry eye"}]}}
    assert mod._record_matches_endpoint(rec, "pt_set", mod.DRY_EYE_PT) is True
    assert mod._record_matches_endpoint(rec, "pt_set", mod.CONJUNCTIVITIS_PT) is False
    assert mod._record_matches_endpoint(rec, "pt_set", mod.OCULAR_CLUSTER) is True
    assert mod._record_matches_endpoint(rec, "serious_cluster", mod.INFECTION_CLUSTER) is False


def test_36_meddra_neurodermatitis_and_prurigo_pn_mapping() -> None:
    pn = mod._ind_exact_query(mod.EXACT_PN_TERMS)
    assert 'patient.drug.drugindication.exact:"Neurodermatitis"' in pn
    assert 'patient.drug.drugindication.exact:"Prurigo"' in pn
    for ok_term in ("Neurodermatitis", "Prurigo", "Prurigo nodularis", "Nodular prurigo"):
        rec = {"patient": {"drug": [{"medicinalproduct": "NEMLUVIO", "drugcharacterization": "1", "drugindication": ok_term, "openfda": {}}]}}
        assert mod._record_matches_indication(rec, "NEMOLIZUMAB", mod.PN_INDICATIONS, "drug_entry_suspect_char1") is True
    for bad_term in ("Actinic prurigo", "Prurigo pigmentosa", "Prurigo of pregnancy"):
        rec = {"patient": {"drug": [{"medicinalproduct": "NEMLUVIO", "drugcharacterization": "1", "drugindication": bad_term, "openfda": {}}]}}
        assert mod._record_matches_indication(rec, "NEMOLIZUMAB", mod.PN_INDICATIONS, "report_level_indication") is False


def test_37_conjunctivitis_excluded_from_infection_cluster_and_foreign_brands_matched() -> None:
    assert "CONJUNCTIVITIS" not in mod.INFECTION_CLUSTER
    assert "MITCHGA" in mod.DRUG_MATCH_TOKENS["NEMOLIZUMAB"]
    assert "ADTRALZA" in mod.DRUG_MATCH_TOKENS["TRALOKINUMAB"]
    rec_jp = {"patient": {"drug": [{"medicinalproduct": "MITCHGA", "drugcharacterization": "1", "drugindication": "Prurigo nodularis", "openfda": {}}]}}
    rec_eu = {"patient": {"drug": [{"medicinalproduct": "ADTRALZA", "drugcharacterization": "1", "drugindication": "Atopic dermatitis", "openfda": {}}]}}
    assert mod._record_matches_drug(rec_jp, "NEMOLIZUMAB") is True
    assert mod._record_matches_drug(rec_eu, "TRALOKINUMAB") is True


def test_38_sparse_zero_event_ddi_exact_conditional_never_inflates_or() -> None:
    # Previously produced pathological HA OR = 102.73 [4.87-2166] despite 0 exposed events and p = 1.00.
    res = mod.safe_fisher_2x2(0, 3, 8, 5392)
    assert res["or_reported"] == 0.0
    assert res["ci95_low"] == 0.0
    assert res["fisher_p"] == 1.0
    assert res["or_method"] == "exact_conditional_zero_exposed"


def test_39_pdb_5l6y_label_seq_id_gaps_20_and_3bpo_receptor_blockade() -> None:
    import pandas as pd

    miss = pd.read_csv(ROOT / "results" / "pdb_missing_residues.csv")
    s5 = miss[miss["pdb_id"] == "5L6Y"].set_index("chain_id")
    assert int(s5["n_internal_missing"].sum()) == 20
    assert int(s5.loc["H", "n_internal_missing"]) == 5
    assert int(s5.loc["L", "n_internal_missing"]) == 0
    assert int(s5.loc["C", "n_internal_missing"]) == 15

    plca = pd.read_csv(ROOT / "results" / "pdb_plca_variant_mapping.csv")
    assert (plca["mapping_status"] == "truncated_from_expressed_construct").all()

    il13 = pd.read_csv(ROOT / "results" / "pdb_il13_epitope_jaccard.csv")
    leb_4r = il13[il13["comparison"].str.contains(r"lebrikizumab \(4I77\) vs 3BPO IL4R")].iloc[0]
    leb_13r = il13[il13["comparison"].str.contains(r"lebrikizumab \(4I77\) vs 3BPO IL13RA1")].iloc[0]
    tral_4r = il13[il13["comparison"].str.contains(r"tralokinumab \(5L6Y\) vs 3BPO IL4R")].iloc[0]
    tral_13r = il13[il13["comparison"].str.contains(r"tralokinumab \(5L6Y\) vs 3BPO IL13RA1")].iloc[0]
    assert float(leb_4r["jaccard"]) > 0.20 and int(leb_4r["n_fab_receptor_clashes_2_5A"]) > 100
    assert float(leb_13r["jaccard"]) == 0.0 and int(leb_13r["n_fab_receptor_clashes_2_5A"]) == 0
    assert float(tral_13r["jaccard"]) > 0.25 and int(tral_13r["n_fab_receptor_clashes_2_5A"]) > 1000
    assert int(tral_4r["n_fab_receptor_clashes_2_5A"]) == 0


def test_40_modern_cip_gate_on_abrocitinib_and_disciplined_mmp_ro5() -> None:
    import pandas as pd

    spec4 = importlib.util.spec_from_file_location("mol_mod", ROOT / "scripts" / "04_interface_and_small_mol_benchmark.py")
    assert spec4 and spec4.loader
    m4 = importlib.util.module_from_spec(spec4)
    spec4.loader.exec_module(m4)

    flat = m4.verify_molecule("CCCS(=O)(=O)NC1CC(C1)N(C)C2=NC=NC3=C2C=CN3")
    cis = m4.verify_molecule("CCCS(=O)(=O)N[C@H]1C[C@@H](N(C)c2ncnc3[nH]ccc23)C1")
    assert flat["n_unassigned_stereocenters"] == 2 and flat["ok"] is False
    assert cis["n_unassigned_stereocenters"] == 0 and cis["ok"] is True
    assert cis["inchikey"] == "IUEWXNHSKRWHDY-PHIMTYICSA-N"

    comps = pd.read_csv(ROOT / "results" / "small_molecule_comparators.csv")
    abro = comps[comps["name"] == "abrocitinib"].iloc[0]
    assert abro["inchikey"] == "IUEWXNHSKRWHDY-PHIMTYICSA-N" and int(abro["n_unassigned_stereocenters"]) == 0

    hyps = pd.read_csv(ROOT / "results" / "insilico_hypotheses.csv")
    assert len(hyps) >= 5
    assert (hyps["n_unassigned_stereocenters"] == 0).all()
    assert (hyps["analog_ro5_violations"] <= hyps["parent_ro5_violations"]).all()
    assert (hyps["delta_clogp"] < 0).all()


def test_41_csv_backed_demographics_uniprot_domains_and_fda_label_warnings() -> None:
    import pandas as pd

    demo = pd.read_csv(ROOT / "results" / "faers_cohort_demographics.csv")
    pn_pemph = demo[demo["group_id"] == "PN_nemo_vs_dupi_NEMOLIZUMAB_pemphigoid_global"].iloc[0]
    assert int(pn_pemph["n_jp"]) >= 50 and int(pn_pemph["n_eu"]) >= 10 and float(pn_pemph["md_pct"]) > 80.0
    ad_nemo_us = demo[demo["group_id"] == "AD_nemo_vs_dupi_NEMOLIZUMAB_US"].iloc[0]
    ad_dupi_us = demo[demo["group_id"] == "AD_nemo_vs_dupi_DUPILUMAB_US"].iloc[0]
    assert float(ad_nemo_us["median_age_yr"]) - float(ad_dupi_us["median_age_yr"]) >= 15.0

    dom = pd.read_csv(ROOT / "results" / "uniprot_domain_features.csv")
    assert len(dom[(dom["gene"] == "OSMR") & (dom["description"] == "Fibronectin type-III 4")]) == 1
    assert len(dom[(dom["gene"] == "IL31RA") & (dom["description"] == "Fibronectin type-III 5")]) == 1

    lab = pd.read_csv(ROOT / "results" / "fda_label_warnings.csv").set_index("brand")
    assert bool(lab.loc["DUPIXENT", "sec5_psoriasis"]) is True
    assert int(lab.loc["DUPIXENT", "n_fda_indications"]) == 9
    assert bool(lab["sec5_hypersensitivity"].all()) is True
