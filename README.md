# Comparative Genetics, Skin Transcriptomics, Structural Epitopes, and Pharmacovigilance of IL-31 and Type 2 Biologics in Chronic Pruritus

Passed internal AI review (2026-12-07).

[![Source and artifact checks](https://github.com/jmbailey-bio/IL31-OSMR-Type2-Neuroimmune-Atlas/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/IL31-OSMR-Type2-Neuroimmune-Atlas/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24935903.svg)](https://doi.org/10.5281/zenodo.24935903)

Retrospective multi-modal translational comparison of IL-31/IL-31RA/OSMR neuroimmune pruritus signaling (nemolizumab) versus IL-4Rα and IL-13 biologics (dupilumab, lebrikizumab, tralokinumab) in prurigo nodularis and atopic dermatitis. Built from 100% live primary data across Open Targets v4, gnomAD, UniProtKB (sequences and domain features), ClinVar, four NCBI GEO skin cohorts, 2026 Drugs@FDA and DailyMed prescribing information, FDA FAERS quarterly ASCII extracts (2024Q3–2026Q3 through 2026-09-30), seven RCSB PDB experimental structures (22PL, 24WD, 6WGL, 3BPN, 3BPO, 4I77, 5L6Y), PubChem, and ChEMBL. Observational and hypothesis-generating; not clinical advice.

## Headline Empirical Findings

- **Genetics, Constraint, and UniProt Domain Reconciliation:** *IL13* (atopic dermatitis score 0.747) and *IL4R* (asthma 0.745, AD 0.701, bullous pemphigoid overall score 0.418 / clinical score 0.685) dominate Open Targets v4 type 2 associations with the tightest loss-of-function constraint (gnomAD LOEUF 0.615 and *IL13RA1* 0.647), whereas *IL31RA* leads prurigo nodularis (0.494). Exact ClinVar-to-UniProt reconciliation verifies 4 pathogenic/likely-pathogenic *OSMR* PLCA1 variants in FN3-3/FN3-4 (529–736), 1 pathogenic *IL31RA* PLCA2 variant (NM_139017.7 p.Ser521Phe → canonical Q8NI17 Ser489 in FN3-5 [421–515]), 1 *OSMR* codon-631 VUS (p.Val631Met, VCV003207179), and 3 common coding variants (including *IL13* rs20541 = canonical P35225 p.Gln144Arg rather than legacy p.Arg130Gln).
- **Human Skin Transcriptomics (4 GEO cohorts, 536 biopsies):** Lesional *OSMR*, *IL4R*, *MMP12*, and *KRT16* rise across atopic dermatitis, psoriasis, and prurigo nodularis (GSE121212 AD *IL13* g = 2.37; GSE210829 PN *KRT16* g = 3.05, FDR = 0.039; *IL31* g = 1.39; *OSMR* g = 0.86), whereas bulk-skin *IL31RA* is heterogeneous across cohorts (increased in GSE121212 AD g = +0.62, FDR = 0.023; flat in PN; reduced in GSE130588/GSE157194 AD and psoriasis). Longitudinal difference-in-differences in GSE130588 shows dupilumab lowers *MMP12* (g = −2.23, FDR = 3.1 × 10⁻⁵), *KRT16* (g = −1.42, FDR = 0.007), and *OSMR* (g = −1.21, FDR = 0.017) alongside macrophage *CD68* (g = −1.22, FDR = 0.007), while cyclosporine reduces *OSMR* similarly in TREATgermany GSE157194 (and raises *POSTN* +1.08, *p* = 0.019), confirming bulk skin cannot separate cellular-infiltrate clearance from cell-intrinsic transcription without single-cell/spatial deconvolution.
- **2026 FDA Labeling & Disjoint FAERS (2024Q3–2026Q3: 148,863 post-2024-08-12 index-biologic cases within 159,394 deduplicated indicated pool; 104 FDA-deleted records excluded):**
  - Exact Drugs@FDA approvals and Section 1/5 warning flags verified in `results/fda_label_warnings.csv`: NEMLUVIO BLA 761390 (PN, 2024-08-12) and BLA 761391 (AD, 2024-12-13); EBGLYSS BLA 761306 (AD, 2024-09-13); ADBRY BLA 761180 (AD, 2021-12-27); DUPIXENT BLA 761055 (9 indications including June 2025 bullous pemphigoid Section 1.8, plus Section 5.7 Psoriasis and Section 5.1 Hypersensitivity across all four biologics).
  - MedDRA PT `Neurodermatitis` captures >99% of US prurigo nodularis FAERS reports (5,404 nemolizumab, 95.5% US; 11,395 dupilumab, 98.0% US; ≤2.03% crossover on AD-only biologics), including international brands `MITCHGA` and `ADTRALZA`.
  - **Ocular surface sparing:** Nemolizumab shows 5.7- to 89-fold lower estimable dry eye and conjunctivitis reporting odds than dupilumab and lebrikizumab across global and US-restricted strata (with 0/5,166 prurigo conjunctivitis events, exact 95% upper bound 0.164). Conversely, US-only lebrikizumab vs. dupilumab elevates Conjunctivitis (ROR 14.31) while reversing Dry eye (ROR 0.30).
  - **Multi-factor pemphigoid confounding:** Global nemolizumab vs. dupilumab pemphigoid disproportionality (ROR 36.82 PN; 29.49 AD) reflects non-US physician reporting (70/72 non-US PN [56 JP, 11 EU, 86.1% MD, median 80 yr]; 41/48 non-US AD [40 JP, 1 EU, 81.3% MD, median 82.5 yr]), an 18-year AD age gap (60 vs. 42 yr), and active-comparator therapeutic inversion from dupilumab's June 2025 BP approval—collapsing to ROR 1.04 (*p* = 1.000) in US-only PN and **ROR 0.81 (*p* = 0.583)** against non-BP-approved lebrikizumab in US-only AD. US-only all-cause fatal outcomes remain elevated (PN ROR 4.30; AD ROR 4.25), pointing to geriatric comorbidity channeling or hub notification capture.
  - **Clean Co-Therapy Analysis:** Non-infectious `CONJUNCTIVITIS` is excluded from `INFECTION_CLUSTER`, zero-event arms report exact conditional OR = 0 with Fisher-inversion 95% bounds (eliminating >100 Haldane–Anscombe artifacts), and heuristic union-find chaining (`DUPI_ics_laba_asthma` max cluster 246) is disclosed explicitly.
- **3D Structural Ablation (960-pt Shrake–Rupley), Direct 3BPO Proof & Chemical Benchmarking:** Independent 960-point ternary ablation of PDB 22PL quantifies IL-31/IL-31RA site 2 (795.8 Å²) and IL-31/OSMR site 3 (657.4 Å²) with 0.0 Å² direct receptor contact, while PLCA1/PLCA2 FNIII stem domains are physically truncated out of the expressed 22PL constructs (IL-31RA 20–225, OSMR 28–332). Direct superposition onto human IL-13 ternary complex **PDB 3BPO** proves lebrikizumab (4I77) sterically blocks IL-4Rα (Jaccard 0.276, 805 clashes vs. 0 with IL-13Rα1) while tralokinumab (5L6Y, exact 20 internal gaps via `label_seq_id`) blocks IL-13Rα1 (Jaccard 0.333, 2,575 clashes vs. 0 with IL-4Rα). PDB 24WD (apo construct Binder-82-O32-M2, 14,131.1 Da, GRAVY −1.065) surface-patch analysis and ChEMBL-reconciled cis-abrocitinib (`CHEMBL3655081`, modern CIP `useLegacyImplementation=False`) support five Ro5-compliant, hinge- and stereo-preserving in-silico MMP feasibility hypotheses.

## Deliverables

- Preprint Manuscript: [`IL31_OSMR_Type2_Neuroimmune_Atlas_Preprint.md`](IL31_OSMR_Type2_Neuroimmune_Atlas_Preprint.md) | [`IL31_OSMR_Type2_Neuroimmune_Atlas_Preprint.pdf`](IL31_OSMR_Type2_Neuroimmune_Atlas_Preprint.pdf)
- 300-DPI Publication Figures: [`figures/`](figures/) (`Figure1`–`Figure4`)
- Empirical Result Tables (tracked CSV/JSON artifacts): [`results/`](results/)
- Offline Client, Pharmacoepidemiology, Structural & CIP Regression Suite: [`tests/test_openfda_fetch.py`](tests/test_openfda_fetch.py)

## Reproduce

```bash
python -m pip install -r requirements.txt
python scripts/01_genomics_and_geo_cohorts.py
python scripts/02_openfda_faers_ddi_and_labels.py
python scripts/02b_faers_ascii_and_dailymed.py
python scripts/03_pdb_il31_il4r_structural_forensics.py
python scripts/04_interface_and_small_mol_benchmark.py
python scripts/05_generate_figures.py
python scripts/06_compose_preprint.py
python scripts/build_pdf.py
python -m pytest -v tests/test_openfda_fetch.py
```

An optional `OPENFDA_API_KEY` environment variable raises the OpenFDA API rate limit; `scripts/02b_faers_ascii_and_dailymed.py` reproduces all FAERS quarterly ASCII (2024Q3–2026Q3) and DailyMed SPL v2 analyses directly when unauthenticated `api.fda.gov` daily quotas are reached.

## Author & License

Jacob M. Bailey, Independent Researcher. ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772).  
Licensed under MIT (see [`LICENSE`](LICENSE)).
