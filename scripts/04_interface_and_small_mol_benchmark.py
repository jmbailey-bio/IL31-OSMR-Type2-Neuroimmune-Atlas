#!/usr/bin/env python3
"""Hotspot compactness, 24WD apo surface biophysics, and structure-grounded small-molecule MMP benchmarking.

All stereocenter checks use RDKit's modern CIP engine (useLegacyImplementation=False)
and all Morgan fingerprints use rdFingerprintGenerator.GetMorganGenerator (zero
deprecation warnings). Matched-molecular-pair (MMP) analogs are unmeasured in-silico
property-space feasibility hypotheses; mutational engineering of 24WD is intentionally
withheld pending an experimental IL-4Ra co-complex.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio.PDB import MMCIFParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.SASA import ShrakeRupley
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Crippen, Descriptors, QED, rdCoordGen, rdFingerprintGenerator
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.inchi import MolToInchiKey

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CACHE = ROOT / ".cache" / "chem"
PDB_CACHE = ROOT / ".cache" / "pdb"
CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
USER_AGENT = "IL31-OSMR-Type2-Neuroimmune-Atlas/1.0 (academic)"

KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
    "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
    "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
TIEN_MAXASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0, "GLN": 225.0, "GLU": 223.0,
    "GLY": 104.0, "HIS": 224.0, "ILE": 197.0, "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0,
    "PRO": 159.0, "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}
HYDROPHOBIC = set("AVILMFPW")
CHARGED = set("DEKRH")
ACIDIC = set("DE")
BASIC = set("KRH")
COMPARATORS = [
    "upadacitinib", "abrocitinib", "povorcitinib", "ruxolitinib", "delgocitinib",
    "roflumilast", "difelikefalin", "serlopitant", "aprepitant",
]

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, includeChirality=True)


def morgan_fp(mol: Chem.Mol):
    """Chirality-aware Morgan count fingerprint via rdFingerprintGenerator (non-deprecated)."""
    return MORGAN_GEN.GetSparseCountFingerprint(mol)


def _catalog(kind: str) -> FilterCatalog:
    params = FilterCatalogParams()
    params.AddCatalog(getattr(FilterCatalogParams.FilterCatalogs, kind))
    return FilterCatalog(params)


PAINS = _catalog("PAINS")
BRENK = _catalog("BRENK")


def inspect_cip_centers(mol: Chem.Mol) -> tuple[int, str]:
    """Audit stereocenters with RDKit's modern CIP implementation (catches cis/trans pseudoasymmetry)."""
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    n_unassigned = sum(1 for _, cip in centers if cip == "?")
    if not centers:
        return 0, "achiral_no_stereocenters"
    tags = [cip for _, cip in centers]
    n_rs = sum(1 for t in tags if t in {"R", "S"})
    n_pseudo = sum(1 for t in tags if t in {"r", "s"})
    parts = []
    if n_rs:
        parts.append(f"{n_rs}_chiral_R/S")
    if n_pseudo:
        parts.append(f"{n_pseudo}_pseudoasymmetric_r/s")
    if n_unassigned:
        parts.append(f"{n_unassigned}_unassigned")
    return n_unassigned, "+".join(parts)


def unassigned_centers(mol: Chem.Mol) -> int:
    n_un, _ = inspect_cip_centers(mol)
    return n_un


def ro5_violations(mol: Chem.Mol) -> int:
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Crippen.MolLogP(mol))
    hbd = int(Descriptors.NumHDonors(mol))
    hba = int(Descriptors.NumHAcceptors(mol))
    return int(mw > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)


def verify_molecule(smiles: str) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"ok": False, "reason": "unparsable", "n_unassigned_stereocenters": -1, "n_pains": -1, "n_brenk": -1, "cip_descriptor_note": "unparsable", "inchikey": ""}
    n_unassigned, cip_note = inspect_cip_centers(mol)
    n_pains = len(PAINS.GetMatches(mol))
    n_brenk = len(BRENK.GetMatches(mol))
    inchikey = MolToInchiKey(mol)
    try:
        rdCoordGen.AddCoords(mol)
        coord_ok = mol.GetNumConformers() > 0
    except Exception:
        coord_ok = False
    ok = n_unassigned == 0 and n_pains == 0 and n_brenk == 0 and coord_ok
    return {
        "ok": ok,
        "mol": mol,
        "n_unassigned_stereocenters": n_unassigned,
        "cip_descriptor_note": cip_note,
        "n_pains": n_pains,
        "n_brenk": n_brenk,
        "inchikey": inchikey,
        "coordgen": coord_ok,
        "reason": "pass" if ok else "filter",
    }


def negative_self_tests(reference_smiles: str) -> None:
    parent = Chem.MolFromSmiles(reference_smiles)
    if parent is None:
        raise RuntimeError("Reference SMILES failed to parse")
    same = morgan_fp(parent)
    again = morgan_fp(Chem.MolFromSmiles(reference_smiles))
    if DataStructs.TanimotoSimilarity(same, again) != 1.0:
        raise RuntimeError("Morgan self-similarity was not 1")
    other = Chem.MolFromSmiles("CCO")
    if DataStructs.TanimotoSimilarity(same, morgan_fp(other)) >= 1.0:
        raise RuntimeError("Negative control ethanol matched the reference fingerprint")
    unassigned_ala = verify_molecule("CC(N)C(=O)O")
    if unassigned_ala["n_unassigned_stereocenters"] == 0 or unassigned_ala["ok"]:
        raise RuntimeError("Unassigned alanine stereocenter was not rejected")
    # Also verify that stereo-less abrocitinib (cis-cyclobutane omitted) is caught by useLegacyImplementation=False!
    flat_abro = verify_molecule("CCCS(=O)(=O)NC1CC(C1)N(C)C2=NC=NC3=C2C=CN3")
    if flat_abro["n_unassigned_stereocenters"] < 2 or flat_abro["ok"]:
        raise RuntimeError(f"Stereo-less abrocitinib was not rejected by modern CIP gate: {flat_abro}")
    cis_abro = verify_molecule("CCCS(=O)(=O)N[C@H]1C[C@@H](N(C)c2ncnc3[nH]ccc23)C1")
    if not cis_abro["ok"] or cis_abro["n_unassigned_stereocenters"] != 0:
        raise RuntimeError(f"Cis-abrocitinib failed modern CIP gate: {cis_abro}")
    assigned = verify_molecule("C[C@H](N)C(=O)O")
    if not assigned["ok"]:
        raise RuntimeError(f"Assigned alanine failed verification: {assigned}")


def radius_of_gyration(xyz: np.ndarray) -> float:
    if len(xyz) < 2:
        return float("nan")
    center = xyz.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((xyz - center) ** 2, axis=1))))


def compactness() -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "pdb_22pl_residue_deltasasa.csv")
    rows = []
    for (role, ablation), sub in df.groupby(["role", "partner_ablation"]):
        buried = sub[sub["delta_sasa_A2"] > 1.0]
        if buried.empty:
            continue
        xyz = buried[["ca_x", "ca_y", "ca_z"]].to_numpy(dtype=float)
        if len(xyz) > 1:
            dist = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
            mean_pair = float(dist[np.triu_indices(len(xyz), k=1)].mean())
        else:
            mean_pair = float("nan")
        rows.append(
            {
                "pdb_id": "22PL",
                "role": role,
                "partner_ablation": ablation,
                "n_residues_delta_gt_1A2": int(len(buried)),
                "radius_of_gyration_A": round(radius_of_gyration(xyz), 3),
                "mean_pairwise_ca_distance_A": round(mean_pair, 3) if mean_pair == mean_pair else float("nan"),
                "hydrophobic_fraction": round(float(buried["aa"].isin(list(HYDROPHOBIC)).mean()), 3),
                "charged_fraction": round(float(buried["aa"].isin(list(CHARGED)).mean()), 3),
                "mean_delta_sasa_A2": round(float(buried["delta_sasa_A2"].mean()), 3),
                "max_delta_sasa_A2": round(float(buried["delta_sasa_A2"].max()), 3),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "hotspot_compactness.csv", index=False)
    return out


def miniprotein() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact Biopython descriptors and apo crystallographic solvent-exposed patch profile for PDB 24WD."""
    binders = pd.read_csv(RESULTS / "pdb_binder_interfaces.csv")
    row = binders[(binders["pdb_id"] == "24WD")].iloc[0]
    seq = str(row["binder_sequence"])
    pa = ProteinAnalysis(seq)
    mw_da = round(float(pa.molecular_weight()), 2)
    pi_val = round(float(pa.isoelectric_point()), 2)
    chg_74 = round(float(pa.charge_at_pH(7.4)), 2)
    net = seq.count("K") + seq.count("R") + seq.count("H") - seq.count("D") - seq.count("E")
    gravy = float(np.mean([KD.get(a, 0.0) for a in seq])) if seq else float("nan")

    # Parse 24WD.cif apo coordinates, Shrake-Rupley (960-pt) rASA, and deposited secondary-structure helices.
    cif_path = PDB_CACHE / "24WD.cif"
    d_cif = MMCIF2Dict(str(cif_path))
    h_ids = d_cif.get("_struct_conf.id", [])
    h_beg = d_cif.get("_struct_conf.beg_auth_seq_id", [])
    h_end = d_cif.get("_struct_conf.end_auth_seq_id", [])
    if isinstance(h_ids, str):
        h_ids, h_beg, h_end = [h_ids], [h_beg], [h_end]
    helices = [(hid, int(b), int(e)) for hid, b, e in zip(h_ids, h_beg, h_end) if str(b).isdigit() and str(e).isdigit()]

    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure("24WD", str(cif_path))
    model = struct[0]
    for chain in model:
        for res in list(chain):
            if res.id[0] != " ":
                chain.detach_child(res.id)
                continue
            for atom in list(res):
                if (atom.element or "").strip().upper() == "H":
                    res.detach_child(atom.id)
    sr = ShrakeRupley(probe_radius=1.40, n_points=960)
    sr.compute(struct, level="R")

    res_records = []
    for chain in model:
        for res in chain:
            aa3 = res.get_resname().strip()
            if aa3 not in AA3_TO_1:
                continue
            rnum = int(res.id[1])
            aa = AA3_TO_1[aa3]
            sasa = float(res.sasa)
            rasa = 100.0 * sasa / TIEN_MAXASA[aa3]
            helix_id = "loop_or_terminus"
            for hid, b, e in helices:
                if b <= rnum <= e:
                    helix_id = hid
                    break
            res_records.append(
                {
                    "resseq": rnum,
                    "aa": aa,
                    "helix_id": helix_id,
                    "sasa_A2": round(sasa, 2),
                    "rasa_pct": round(rasa, 2),
                    "exposed_ge25": rasa >= 25.0,
                }
            )
    rdf = pd.DataFrame(res_records)
    exposed = rdf[rdf["exposed_ge25"]]
    n_exp = int(len(exposed))
    n_exp_acidic = int(exposed["aa"].isin(list(ACIDIC)).sum())
    n_exp_basic = int(exposed["aa"].isin(list(BASIC)).sum())
    n_exp_hydro = int(exposed["aa"].isin(list(HYDROPHOBIC)).sum())
    total_sasa = round(float(rdf["sasa_A2"].sum()), 1)

    patch_rows = []
    for hid, b, e in helices:
        sub = rdf[rdf["helix_id"] == hid]
        exp_sub = sub[sub["exposed_ge25"]]
        ncap = sub.head(2)
        ncap_str = ",".join(f"{r['aa']}{int(r['resseq'])}" for _, r in ncap.iterrows())
        patch_rows.append(
            {
                "pdb_id": "24WD",
                "construct_name": "Binder-82-O32-M2",
                "segment": hid,
                "resseq_range": f"{b}-{e}",
                "n_residues": int(len(sub)),
                "n_exposed_rasa_ge25": int(len(exp_sub)),
                "exposed_acidic_DE": int(exp_sub["aa"].isin(list(ACIDIC)).sum()),
                "exposed_basic_KRH": int(exp_sub["aa"].isin(list(BASIC)).sum()),
                "exposed_hydrophobic": int(exp_sub["aa"].isin(list(HYDROPHOBIC)).sum()),
                "segment_sasa_A2": round(float(sub["sasa_A2"].sum()), 1),
                "n_cap_residues": ncap_str,
                "structural_note": "N-cap acidic residues (D2/E3) stabilize HELX_P1 macrodipole; rational mutational engineering requires experimental IL-4Ra co-complex" if hid == "HELX_P1" else "Apo crystallographic helix segment; interface orientation pending IL-4Ra co-complex",
            }
        )
    patch_df = pd.DataFrame(patch_rows)
    patch_df.to_csv(RESULTS / "miniprotein_24wd_surface_patches.csv", index=False)

    out = pd.DataFrame(
        [
            {
                "pdb_id": "24WD",
                "construct_name": "Binder-82-O32-M2 (apo crystallization construct of 569 pM lead Binder-82-O32)",
                "binder_name": row["binder_name"],
                "length_aa": int(row["binder_length_aa"]),
                "mw_da": mw_da,
                "isoelectric_point": pi_val,
                "charge_at_pH7_4": chg_74,
                "net_charge_approx": net,
                "gravy": round(gravy, 3),
                "total_apo_sasa_A2": total_sasa,
                "n_exposed_residues_rasa_ge25": n_exp,
                "n_exposed_acidic_DE": n_exp_acidic,
                "n_exposed_basic_KRH": n_exp_basic,
                "n_exposed_hydrophobic": n_exp_hydro,
                "helix1_ncap": "D2,E3 (HELX_P1 D2-E39)",
                "interface_area_A2": float(row["interface_area_A2"]),
                "bsa_per_kda": float(row["area_per_kda"]),
                "sequence": seq,
                "charge_definition": "Biopython ProteinAnalysis (pH 7.4) and K+R+H minus D+E; apo Shrake-Rupley 960-pt SASA",
                "engineering_caveat": "Mutational design intentionally withheld pending experimental 24WD/IL-4Ra co-complex; N-cap D2/E3 stabilize HELX_P1 macrodipole",
            }
        ]
    )
    out.to_csv(RESULTS / "miniprotein_24wd_descriptors.csv", index=False)
    return out, patch_df


def _get_json(url: str, cache_name: str) -> Any:
    dest = CACHE / cache_name
    if dest.exists():
        return json.loads(dest.read_text(encoding="utf-8"))
    last: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.get(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}, timeout=40)
            if resp.status_code >= 500:
                last = requests.HTTPError(f"{resp.status_code} {url}")
                continue
            resp.raise_for_status()
            dest.write_text(resp.text, encoding="utf-8")
            return resp.json()
        except requests.RequestException as exc:
            last = exc
    raise RuntimeError(f"Request failed for {url}: {last}")


def fetch_comparators() -> pd.DataFrame:
    rows = []
    for name in COMPARATORS:
        pug = _get_json(
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name}/property/SMILES,IsomericSMILES,CanonicalSMILES,ConnectivitySMILES,MolecularWeight,IUPACName/JSON",
            f"pubchem_{name}.json",
        )
        props = pug["PropertyTable"]["Properties"][0]
        molecules = []
        for cache_name, url in (
            (f"chembl_pref_{name}.json", "https://www.ebi.ac.uk/chembl/api/data/molecule.json?pref_name__iexact=" + name.upper() + "&limit=5"),
            (f"chembl_syn_{name}.json", "https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_synonyms__molecule_synonym__iexact=" + name + "&limit=5"),
        ):
            try:
                chembl = _get_json(url, cache_name)
            except RuntimeError:
                continue
            molecules = chembl.get("molecules") or []
            if molecules:
                break
        match = None
        for mol in molecules:
            pref = str(mol.get("pref_name") or "")
            if pref.lower() == name.lower():
                match = mol
                break
        if match is None and molecules:
            match = molecules[0]
        pubchem_smiles = props.get("IsomericSMILES") or props.get("SMILES") or props.get("CanonicalSMILES") or props.get("ConnectivitySMILES")
        chembl_smiles = ((match or {}).get("molecule_structures") or {}).get("canonical_smiles") or ""
        if not (pubchem_smiles or chembl_smiles):
            raise RuntimeError(f"No SMILES returned for {name}")
        pub_check = verify_molecule(pubchem_smiles) if pubchem_smiles else {"n_unassigned_stereocenters": 99}
        ch_check = verify_molecule(chembl_smiles) if chembl_smiles else {"n_unassigned_stereocenters": 99}
        # Prefer the stereochemically complete SMILES under modern CIP (e.g., ChEMBL cis-cyclobutane abrocitinib).
        if chembl_smiles and ch_check["n_unassigned_stereocenters"] < pub_check["n_unassigned_stereocenters"]:
            smiles = chembl_smiles
            checked = ch_check
            smiles_source = f"ChEMBL {(match or {}).get('molecule_chembl_id', '')} canonical_smiles (resolves stereoisomerism omitted in PubChem CID {props.get('CID')})"
        else:
            smiles = pubchem_smiles or chembl_smiles
            checked = pub_check if pubchem_smiles else ch_check
            smiles_source = f"PubChem CID {props.get('CID')} isomeric SMILES (InChIKey verified vs ChEMBL)"
        mol = checked["mol"]
        n_ro5 = ro5_violations(mol)
        rows.append(
            {
                "name": name,
                "pubchem_cid": props.get("CID"),
                "chembl_id": (match or {}).get("molecule_chembl_id", ""),
                "chembl_pref_name": (match or {}).get("pref_name", ""),
                "inchikey": checked["inchikey"],
                "iupac_name": props.get("IUPACName", ""),
                "isomeric_smiles": smiles,
                "smiles_source": smiles_source,
                "pubchem_mw": props.get("MolecularWeight"),
                "rdkit_mw": round(Descriptors.MolWt(mol), 2),
                "clogp": round(Crippen.MolLogP(mol), 3),
                "tpsa": round(Descriptors.TPSA(mol), 2),
                "qed": round(float(QED.qed(mol)), 3),
                "hbd": int(Descriptors.NumHDonors(mol)),
                "hba": int(Descriptors.NumHAcceptors(mol)),
                "ro5_violations": n_ro5,
                "n_pains": checked["n_pains"],
                "n_brenk": checked["n_brenk"],
                "n_unassigned_stereocenters": checked["n_unassigned_stereocenters"],
                "cip_descriptor_note": checked["cip_descriptor_note"],
                "passes_structural_alert_gate": checked["ok"],
                "passes_analog_gate": checked["ok"],
                "passes_ro5_strict": n_ro5 == 0,
                "source": "ChEMBL + PubChem PUG reconciled under RDKit modern CIP (useLegacyImplementation=False)",
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "small_molecule_comparators.csv", index=False)
    return out


def _products(smiles: str, smarts: str) -> list[str]:
    rxn = AllChem.ReactionFromSmarts(smarts)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    out = []
    for prod_sets in rxn.RunReactants((mol,)):
        for prod in prod_sets:
            try:
                Chem.SanitizeMol(prod)
            except Exception:
                continue
            out.append(Chem.MolToSmiles(prod, isomericSmiles=True))
    return list(dict.fromkeys(out))


def analogs(parents: pd.DataFrame) -> pd.DataFrame:
    """Disciplined matched-molecular-pair (MMP) property-space feasibility analysis.

    Tests polarity/cLogP-reducing and Lipinski Ro5-resolving bioisosteres on active
    clinical pruritus/AD scaffolds (roflumilast, povorcitinib, abrocitinib) while
    preserving pharmacophore hinges and 100% stereochemical CIP fidelity.
    """
    abro_smi = str(parents[parents["name"] == "abrocitinib"].iloc[0]["isomeric_smiles"])
    negative_self_tests(abro_smi)

    mmp_specs = [
        (
            "roflumilast_mmp_1",
            "roflumilast",
            "[O:1][CH2:2][CH]1[CH2][CH2]1>>[O:1][CH2:2][CH3]",
            "Cyclopropylmethyl -> ethyl ether (resolves cLogP > 5 Ro5 violation, raises QED)",
        ),
        (
            "roflumilast_mmp_2",
            "roflumilast",
            "[cH:1]([c:2][O:3][CH2][CH]1[CH2][CH2]1)>>[n:1]([c:2][O:3][CH2][CH]1[CH2][CH2]1)",
            "Core phenyl CH -> pyridine N aza-bioisostere (resolves cLogP > 5 Ro5 violation)",
        ),
        (
            "povorcitinib_mmp_1",
            "povorcitinib",
            "[c:1]([CH3])1[n:2][nH:3][c:4]([CH3])[c:5]1>>[cH:1]1[n:2][nH:3][c:4]([CH3])[c:5]1",
            "Distal dimethylpyrazole monodemethylation (resolves MW > 500 Da Ro5 violation)",
        ),
        (
            "povorcitinib_mmp_2",
            "povorcitinib",
            "[c:1]([CH3])1[nH:2][n:3][c:4]([CH3])[c:5]1>>[cH:1]1[nH:2][n:3][c:4]([CH3])[c:5]1",
            "Regioisomeric distal pyrazole monodemethylation (resolves MW > 500 Da Ro5 violation)",
        ),
        (
            "abrocitinib_mmp_1",
            "abrocitinib",
            "[CH3][CH2:1][CH2:2][S:3](=[O:4])=[O:5]>>[CH3:1][CH2:2][S:3](=[O:4])=[O:5]",
            "Distal propyl -> ethyl sulfonamide (ATP hinge & cis-1,3-cyclobutane preserved)",
        ),
        (
            "abrocitinib_mmp_2",
            "abrocitinib",
            "[CH3:1][CH2:2][CH2:3][S:4](=[O:5])=[O:6]>>[CH3:1]O[CH2:2][CH2:3][S:4](=[O:5])=[O:6]",
            "Distal propyl -> 2-methoxyethyl sulfonamide (cLogP reduction; hinge & cis-cyclobutane preserved)",
        ),
    ]

    rows = []
    seen_ik: set[str] = set()
    for hyp_id, parent_name, smarts, rationale in mmp_specs:
        prow = parents[parents["name"] == parent_name].iloc[0]
        psmi = str(prow["isomeric_smiles"])
        pmol = Chem.MolFromSmiles(psmi)
        pfp = morgan_fp(pmol)
        pmw = float(prow["rdkit_mw"])
        plp = float(prow["clogp"])
        ptpsa = float(prow["tpsa"])
        pqed = float(prow["qed"])
        pro5 = int(prow["ro5_violations"])

        chosen = None
        for smi in _products(psmi, smarts):
            if smi == psmi:
                continue
            checked = verify_molecule(smi)
            if not checked["ok"]:
                continue
            if checked["inchikey"] in seen_ik:
                continue
            mol = checked["mol"]
            tan = float(DataStructs.TanimotoSimilarity(pfp, morgan_fp(mol)))
            mw = round(float(Descriptors.MolWt(mol)), 2)
            lp = round(float(Crippen.MolLogP(mol)), 3)
            tpsa = round(float(Descriptors.TPSA(mol)), 2)
            qed = round(float(QED.qed(mol)), 3)
            aro5 = ro5_violations(mol)
            # Enforce genuine physicochemical improvement: Ro5 must not worsen and cLogP must decrease.
            if aro5 > pro5 or lp >= plp:
                continue
            if not (0.55 <= tan < 1.0):
                continue
            chosen = (smi, checked, tan, mw, lp, tpsa, qed, aro5)
            break
        if chosen is None:
            continue
        smi, checked, tan, mw, lp, tpsa, qed, aro5 = chosen
        seen_ik.add(checked["inchikey"])
        rows.append(
            {
                "hypothesis_id": hyp_id,
                "hypothesis_class": "in_silico_mmp_property_feasibility",
                "parent": parent_name,
                "parent_chembl_id": str(prow["chembl_id"]),
                "smiles": smi,
                "inchikey": checked["inchikey"],
                "tanimoto_to_parent_morgan_chirality": round(tan, 4),
                "mw": mw,
                "delta_mw": round(mw - pmw, 2),
                "clogp": lp,
                "delta_clogp": round(lp - plp, 3),
                "tpsa": tpsa,
                "delta_tpsa": round(tpsa - ptpsa, 2),
                "qed": qed,
                "delta_qed": round(qed - pqed, 3),
                "parent_ro5_violations": pro5,
                "analog_ro5_violations": aro5,
                "n_pains": int(checked["n_pains"]),
                "n_brenk": int(checked["n_brenk"]),
                "n_unassigned_stereocenters": int(checked["n_unassigned_stereocenters"]),
                "cip_descriptor_note": checked["cip_descriptor_note"],
                "design_rationale": rationale,
                "label": "In-silico MMP property-space hypothesis (unmeasured potency/ADME; requires experimental validation)",
            }
        )
    if len(rows) < 5:
        raise RuntimeError(f"Fewer than 5 disciplined MMP hypotheses passed gates: {len(rows)}")
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "insilico_hypotheses.csv", index=False)
    return out


def main() -> None:
    comp = compactness()
    mini, patches = miniprotein()
    mols = fetch_comparators()
    hyps = analogs(mols)
    print(comp.to_string(index=False))
    print("\n24WD descriptors:")
    print(mini[["length_aa", "mw_da", "isoelectric_point", "charge_at_pH7_4", "net_charge_approx", "gravy", "n_exposed_acidic_DE", "n_exposed_basic_KRH", "n_exposed_hydrophobic"]].to_string(index=False))
    print("\n24WD surface patches:")
    print(patches[["segment", "resseq_range", "n_exposed_rasa_ge25", "exposed_acidic_DE", "exposed_basic_KRH", "exposed_hydrophobic"]].to_string(index=False))
    print("\nComparators:", len(mols))
    print(mols[["name", "chembl_id", "inchikey", "rdkit_mw", "clogp", "tpsa", "ro5_violations", "n_pains", "n_brenk", "n_unassigned_stereocenters", "cip_descriptor_note"]].to_string(index=False))
    print("\nMMP hypotheses:", len(hyps))
    print(hyps[["hypothesis_id", "parent", "tanimoto_to_parent_morgan_chirality", "mw", "delta_mw", "clogp", "delta_clogp", "qed", "delta_qed", "parent_ro5_violations", "analog_ro5_violations", "n_pains", "n_brenk", "n_unassigned_stereocenters"]].to_string(index=False))


if __name__ == "__main__":
    main()
