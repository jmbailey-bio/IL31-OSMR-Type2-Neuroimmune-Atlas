#!/usr/bin/env python3
"""Direct coordinate forensics for 22PL, 24WD, 6WGL, 3BPN, 3BPO, 4I77, and 5L6Y.

Shrake-Rupley SASA uses probe_radius 1.40 and n_points 960. Internal missing
residues are computed strictly from mmCIF _atom_site.label_seq_id against
_pdbx_poly_seq_scheme (immune to Kabat/Chothia insertion codes). Superposition
cores with fewer than 40 atoms at or below 2.0 angstroms are reported as NaN.
"""

from __future__ import annotations

import json
import ssl
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.PDB import MMCIFParser, Superimposer
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.StructureBuilder import StructureBuilder
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from scipy.spatial import cKDTree

try:
    import certifi

    SSL_CTX: ssl.SSLContext | None = ssl.create_default_context(cafile=certifi.where())
except Exception:
    SSL_CTX = None

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "pdb"
RESULTS = ROOT / "results"
CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
USER_AGENT = "IL31-OSMR-Type2-Neuroimmune-Atlas/1.0 (academic)"

PDB_IDS = ["22PL", "24WD", "6WGL", "3BPN", "3BPO", "4I77", "5L6Y"]
GLYCAN_RESNAMES = {"NAG", "BMA", "MAN", "FUC", "GAL", "SIA", "NDG", "FUL"}
SHRAKE_N_POINTS = 960
CLASH_CUTOFF_A = 2.5
UNIPROT_IDS = {
    "IL31": "Q6EBC2",
    "IL31RA": "Q8NI17",
    "OSMR": "Q99650",
    "IL4": "P05112",
    "IL4R": "P24394",
    "IL13": "P35225",
    "IL13RA1": "P78552",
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
RESIDUE_MASS = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886, "C": 103.1388, "E": 129.1155,
    "Q": 128.1307, "G": 57.0519, "H": 137.1411, "I": 113.1594, "L": 113.1594, "K": 128.1741,
    "M": 131.1926, "F": 147.1766, "P": 97.1167, "S": 87.0782, "T": 101.1051, "W": 186.2132,
    "Y": 163.1760, "V": 99.1326,
}
CONTACT_A = 4.5
CORE_MIN_ATOMS = 40
CORE_CUTOFF = 2.0

ALIGNER = PairwiseAligner()
ALIGNER.mode = "local"
ALIGNER.substitution_matrix = substitution_matrices.load("BLOSUM62")
ALIGNER.open_gap_score = -10
ALIGNER.extend_gap_score = -0.5


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    opener = urllib.request.urlopen(req, timeout=90, context=SSL_CTX) if SSL_CTX is not None else urllib.request.urlopen(req, timeout=90)
    with opener as resp:
        dest.write_bytes(resp.read())
    return dest


def fetch_uniprot() -> dict[str, str]:
    seqs = {}
    for name, acc in UNIPROT_IDS.items():
        cfile = CACHE / f"{acc}.json"
        if cfile.exists():
            payload = json.loads(cfile.read_text(encoding="utf-8"))
        else:
            payload = requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", headers={"User-Agent": USER_AGENT}, timeout=40).json()
            cfile.write_text(json.dumps({"sequence": payload["sequence"]["value"], "length": payload["sequence"]["length"]}), encoding="utf-8")
            payload = json.loads(cfile.read_text(encoding="utf-8"))
        seqs[name] = payload["sequence"] if isinstance(payload["sequence"], str) else payload["sequence"]["value"]
    return seqs


def rcsb_meta(pdb_id: str) -> dict[str, Any]:
    cfile = CACHE / f"{pdb_id}_entry.json"
    if not cfile.exists():
        payload = requests.get(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}", headers={"User-Agent": USER_AGENT}, timeout=40)
        payload.raise_for_status()
        cfile.write_text(payload.text, encoding="utf-8")
    j = json.loads(cfile.read_text(encoding="utf-8"))
    info = j.get("rcsb_entry_info") or {}
    acc = j.get("rcsb_accession_info") or {}
    exp = (j.get("exptl") or [{}])[0]
    cit = j.get("rcsb_primary_citation") or {}
    return {
        "method": exp.get("method") or "",
        "resolution_A": (info.get("resolution_combined") or [None])[0],
        "deposition_date": str(acc.get("deposit_date") or "")[:10],
        "release_date": str(acc.get("initial_release_date") or "")[:10],
        "title": (j.get("struct") or {}).get("title") or "",
        "citation_title": cit.get("title") or "",
        "citation_year": cit.get("year"),
        "citation_authors": "; ".join(cit.get("rcsb_authors") or []),
        "citation_pmid": cit.get("pdbx_database_id_pub_med") or "",
    }


def protein_residues(chain: Any) -> list[Any]:
    out = []
    for res in chain:
        if res.id[0] != " ":
            continue
        if res.get_resname().strip() not in AA3_TO_1:
            continue
        if "CA" not in res:
            continue
        out.append(res)
    return out


def seq_of(residues: list[Any]) -> str:
    return "".join(AA3_TO_1[r.get_resname().strip()] for r in residues)


def align_to_uniprot(obs_seq: str, up_seq: str) -> tuple[float, dict[int, int]]:
    if len(obs_seq) < 8:
        return 0.0, {}
    aln = ALIGNER.align(up_seq, obs_seq)[0]
    mapping: dict[int, int] = {}
    matches = 0
    aligned = 0
    up_ranges, obs_ranges = aln.aligned
    for (us, ue), (qs, qe) in zip(up_ranges, obs_ranges):
        for u, q in zip(range(us, ue), range(qs, qe)):
            aligned += 1
            mapping[q] = u + 1  # 1-based UniProt index; q is 0-based in the observed string
            if up_seq[u] == obs_seq[q]:
                matches += 1
    ident = matches / aligned if aligned else 0.0
    return ident, mapping


def heavy_coords(res: Any) -> np.ndarray:
    pts = [a.get_coord() for a in res if (a.element or "").strip().upper() != "H"]
    if not pts:
        return np.zeros((0, 3))
    return np.vstack(pts)


def min_dist(res: Any, coords: np.ndarray, tree: cKDTree | None = None) -> float:
    rc = heavy_coords(res)
    if len(rc) == 0 or len(coords) == 0:
        return float("nan")
    if tree is None:
        tree = cKDTree(coords)
    d, _ = tree.query(rc, k=1)
    return float(np.min(d))


def build_structure(groups: dict[str, list[Any]]) -> Any:
    sb = StructureBuilder()
    sb.init_structure("sasa")
    sb.init_model(0)
    for cid, residues in groups.items():
        sb.init_chain(cid[:1] if False else cid)
        chain = sb.structure[0][cid]
        for res in residues:
            copied = res.copy()
            for atom in list(copied):
                if (atom.element or "").strip().upper() == "H":
                    copied.detach_child(atom.id)
            # Residue ids must be unique inside the new chain.
            chain.add(copied)
    return sb.structure


def residue_sasa(groups: dict[str, list[Any]]) -> dict[tuple[str, tuple[Any, ...]], float]:
    sr = ShrakeRupley(probe_radius=1.40, n_points=SHRAKE_N_POINTS)
    if sr.n_points != SHRAKE_N_POINTS or abs(sr.probe_radius - 1.40) > 1e-9:
        raise RuntimeError(f"Shrake-Rupley settings drifted from {SHRAKE_N_POINTS} points and 1.40 A")
    st = build_structure(groups)
    sr.compute(st, level="R")
    out = {}
    for cid, residues in groups.items():
        for original, copied in zip(residues, st[0][cid]):
            out[(cid, original.id)] = float(copied.sasa)
    return out


def chain_coords(residues: list[Any]) -> np.ndarray:
    blocks = [heavy_coords(r) for r in residues]
    blocks = [b for b in blocks if len(b)]
    if not blocks:
        return np.zeros((0, 3))
    return np.vstack(blocks)


def contact_mask(query: list[Any], partner_coords: np.ndarray, cutoff: float = CONTACT_A) -> set[int]:
    """Return indices into query whose heavy atoms approach partner_coords."""
    if len(partner_coords) == 0:
        return set()
    tree = cKDTree(partner_coords)
    hits = set()
    for i, res in enumerate(query):
        rc = heavy_coords(res)
        if len(rc) and len(tree.query_ball_point(rc, cutoff)):
            # query_ball_point on an array returns a list of lists
            balls = tree.query_ball_point(rc, cutoff)
            if any(len(b) for b in balls):
                hits.add(i)
    return hits


def buried_area(sasa_alone_a: dict, sasa_alone_b: dict, sasa_complex: dict, key_a: list, key_b: list) -> float:
    ba = sum(max(0.0, sasa_alone_a[k] - sasa_complex.get(k, sasa_alone_a[k])) for k in key_a)
    bb = sum(max(0.0, sasa_alone_b[k] - sasa_complex.get(k, sasa_alone_b[k])) for k in key_b)
    return 0.5 * (ba + bb)


def superpose(ref_res: list[Any], ref_map: dict[int, int], mob_res: list[Any], mob_map: dict[int, int]) -> dict[str, Any]:
    ref_by = {ref_map[i]: ref_res[i] for i in range(len(ref_res)) if i in ref_map}
    mob_by = {mob_map[i]: mob_res[i] for i in range(len(mob_res)) if i in mob_map}
    common = sorted(set(ref_by) & set(mob_by))
    if len(common) < 3:
        return {"n_common_ca": len(common), "rmsd_global_A": float("nan"), "rmsd_core_A": float("nan"), "n_core_le2A": 0, "rot": None, "tran": None}
    ref_atoms = [ref_by[i]["CA"] for i in common]
    mob_atoms = [mob_by[i]["CA"] for i in common]
    sup = Superimposer()
    sup.set_atoms(ref_atoms, mob_atoms)
    global_rmsd = float(sup.rms)
    rot, tran = sup.rotran
    core = list(common)
    converged = False
    last_n = 0
    for _ in range(8):
        sup.set_atoms([ref_by[i]["CA"] for i in core], [mob_by[i]["CA"] for i in core])
        rot, tran = sup.rotran
        kept = []
        for i in common:
            moved = np.dot(mob_by[i]["CA"].get_coord(), rot) + tran
            if float(np.linalg.norm(ref_by[i]["CA"].get_coord() - moved)) <= CORE_CUTOFF:
                kept.append(i)
        last_n = len(kept)
        if len(kept) < CORE_MIN_ATOMS:
            converged = False
            break
        converged = True
        if len(kept) == len(core):
            break
        core = kept
    if not converged:
        return {"n_common_ca": len(common), "rmsd_global_A": round(global_rmsd, 3), "rmsd_core_A": float("nan"), "n_core_le2A": int(last_n), "rot": sup.rotran[0], "tran": sup.rotran[1]}
    sup.set_atoms([ref_by[i]["CA"] for i in core], [mob_by[i]["CA"] for i in core])
    return {"n_common_ca": len(common), "rmsd_global_A": round(global_rmsd, 3), "rmsd_core_A": round(float(sup.rms), 3), "n_core_le2A": len(core), "rot": sup.rotran[0], "tran": sup.rotran[1]}


def peptide_mw(seq: str) -> float:
    clean = "".join(a for a in seq if a in AA3_TO_1.values())
    if not clean:
        return 0.0
    return round(float(ProteinAnalysis(clean).molecular_weight()), 2)


def _as_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x) for x in val]
    return [str(val)]


def parse_mmcif_audit(cif_path: Path) -> dict[str, Any]:
    """Extract exact label_seq_id gaps, SEQRES lengths, construct bounds, engineered diffs, and glycans."""
    d = MMCIF2Dict(str(cif_path))
    groups = _as_list(d.get("_atom_site.group_PDB"))
    comps = _as_list(d.get("_atom_site.label_comp_id"))
    auth_asym = _as_list(d.get("_atom_site.auth_asym_id"))
    label_seq = _as_list(d.get("_atom_site.label_seq_id"))
    auth_seq = _as_list(d.get("_atom_site.auth_seq_id"))
    ins_code = _as_list(d.get("_atom_site.pdbx_PDB_ins_code"))
    atom_id = _as_list(d.get("_atom_site.label_atom_id"))
    model_num = _as_list(d.get("_atom_site.pdbx_PDB_model_num"))
    if not model_num:
        model_num = ["1"] * len(groups)

    first_model = model_num[0] if model_num else "1"
    glycans: set[tuple[str, str, str, str]] = set()
    obs_label_seq: dict[str, set[int]] = {}
    for g, comp, ch, lseq, aseq, ic, aid, mnum in zip(groups, comps, auth_asym, label_seq, auth_seq, ins_code, atom_id, model_num):
        if mnum != first_model:
            continue
        if g == "HETATM" and comp in GLYCAN_RESNAMES:
            glycans.add((ch, aseq, ic, comp))
        if g == "ATOM" and aid == "CA" and comp in AA3_TO_1 and lseq.isdigit():
            obs_label_seq.setdefault(ch, set()).add(int(lseq))

    scheme_strand = _as_list(d.get("_pdbx_poly_seq_scheme.pdb_strand_id"))
    scheme_seq = _as_list(d.get("_pdbx_poly_seq_scheme.seq_id"))
    seqres_len: dict[str, int] = {}
    for st, sid in zip(scheme_strand, scheme_seq):
        if sid.isdigit():
            seqres_len[st] = max(seqres_len.get(st, 0), int(sid))

    ref_strand = _as_list(d.get("_struct_ref_seq.pdbx_strand_id"))
    ref_beg = _as_list(d.get("_struct_ref_seq.db_align_beg"))
    ref_end = _as_list(d.get("_struct_ref_seq.db_align_end"))
    construct_bounds: dict[str, tuple[int, int]] = {}
    for st, beg, end in zip(ref_strand, ref_beg, ref_end):
        if beg.isdigit() and end.isdigit():
            b_i, e_i = int(beg), int(end)
            if st in construct_bounds:
                construct_bounds[st] = (min(construct_bounds[st][0], b_i), max(construct_bounds[st][1], e_i))
            else:
                construct_bounds[st] = (b_i, e_i)

    dif_st = _as_list(d.get("_struct_ref_seq_dif.pdbx_pdb_strand_id"))
    dif_mon = _as_list(d.get("_struct_ref_seq_dif.mon_id"))
    dif_db = _as_list(d.get("_struct_ref_seq_dif.db_mon_id"))
    dif_pos = _as_list(d.get("_struct_ref_seq_dif.pdbx_seq_db_seq_num"))
    dif_det = _as_list(d.get("_struct_ref_seq_dif.details"))
    chain_diffs: dict[str, list[str]] = {}
    for st, mon, db, pos, det in zip(dif_st, dif_mon, dif_db, dif_pos, dif_det):
        det_l = det.lower()
        if any(k in det_l for k in ("engineered", "mutation", "conflict", "variant")) and mon in AA3_TO_1 and db in AA3_TO_1 and pos.isdigit():
            chain_diffs.setdefault(st, []).append(f"{AA3_TO_1[db]}{pos}{AA3_TO_1[mon]}({det.strip()})")

    chain_gaps: dict[str, dict[str, int]] = {}
    for ch, obs in obs_label_seq.items():
        lo, hi = min(obs), max(obs)
        span = hi - lo + 1
        slen = seqres_len.get(ch, span)
        chain_gaps[ch] = {
            "seqres_length": slen,
            "n_observed_residues": len(obs),
            "label_seq_min": lo,
            "label_seq_max": hi,
            "n_internal_missing": span - len(obs),
            "n_terminal_missing": max(0, slen - span),
        }
    return {
        "n_stripped_glycans": len(glycans),
        "chain_gaps": chain_gaps,
        "construct_bounds": construct_bounds,
        "chain_diffs": chain_diffs,
    }


def sequence_mismatches_vs_uniprot(comp: dict[str, Any], up_seq: str) -> list[str]:
    if not up_seq or not comp.get("uniprot_map"):
        return []
    obs = comp["sequence"]
    out = []
    for q_idx, up_pos in sorted(comp["uniprot_map"].items()):
        if 1 <= up_pos <= len(up_seq) and obs[q_idx] != up_seq[up_pos - 1]:
            out.append(f"{up_seq[up_pos - 1]}{up_pos}{obs[q_idx]}")
    return out


def count_steric_clashes(mobile_coords: np.ndarray, rot: np.ndarray, tran: np.ndarray, target_coords: np.ndarray, cutoff: float = CLASH_CUTOFF_A) -> int:
    if rot is None or len(mobile_coords) == 0 or len(target_coords) == 0:
        return 0
    moved = np.dot(mobile_coords, rot) + tran
    tree = cKDTree(target_coords)
    balls = tree.query_ball_point(moved, cutoff)
    return int(sum(len(b) for b in balls))


def assign_chains(model: Any, uniprot: dict[str, str]) -> list[dict[str, Any]]:
    assigned = []
    for chain in model:
        residues = protein_residues(chain)
        if len(residues) < 8:
            continue
        obs = seq_of(residues)
        best_name, best_ident, best_map = "", 0.0, {}
        for name, seq in uniprot.items():
            ident, mapping = align_to_uniprot(obs, seq)
            if ident > best_ident:
                best_name, best_ident, best_map = name, ident, mapping
        role = best_name if best_ident >= 0.80 and len(best_map) >= 20 else "binder"
        assigned.append(
            {
                "chain_id": chain.id,
                "residues": residues,
                "sequence": obs,
                "role": role,
                "identity": round(best_ident, 3),
                "uniprot_map": best_map if role != "binder" else {},
                "n_residues": len(residues),
            }
        )
    return assigned


def pick_role(assigned: list[dict[str, Any]], role: str) -> dict[str, Any]:
    cands = [a for a in assigned if a["role"] == role]
    if not cands:
        raise RuntimeError(f"No chain assigned to {role}")
    return max(cands, key=lambda a: a["n_residues"])


def internal_missing(residues: list[Any]) -> tuple[int, int, int, int]:
    nums = sorted({int(r.id[1]) for r in residues})
    if not nums:
        return 0, 0, 0, 0
    span = nums[-1] - nums[0] + 1
    return nums[0], nums[-1], len(nums), span - len(nums)


def jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return float("nan")
    return round(len(a & b) / len(a | b), 4)


def uniprot_contacts(component: dict[str, Any], partner_coords: np.ndarray) -> set[int]:
    hits = set()
    if len(partner_coords) == 0:
        return hits
    tree = cKDTree(partner_coords)
    for i, res in enumerate(component["residues"]):
        rc = heavy_coords(res)
        if len(rc) == 0:
            continue
        balls = tree.query_ball_point(rc, CONTACT_A)
        if any(len(b) for b in balls):
            up = component["uniprot_map"].get(i)
            if up:
                hits.add(int(up))
    return hits


def transformed_contacts(mobile: dict[str, Any], rot: np.ndarray, tran: np.ndarray, partner_coords: np.ndarray) -> set[int]:
    if rot is None or len(partner_coords) == 0:
        return set()
    tree = cKDTree(partner_coords)
    hits = set()
    for i, res in enumerate(mobile["residues"]):
        rc = heavy_coords(res)
        if len(rc) == 0:
            continue
        moved = np.dot(rc, rot) + tran
        balls = tree.query_ball_point(moved, CONTACT_A)
        if any(len(b) for b in balls):
            up = mobile["uniprot_map"].get(i)
            if up:
                hits.add(int(up))
    return hits


def keys_for(component: dict[str, Any]) -> list[tuple[str, tuple[Any, ...]]]:
    return [(component["chain_id"], res.id) for res in component["residues"]]


def delta_table(component: dict[str, Any], sasa_with: dict, sasa_without: dict) -> list[dict[str, Any]]:
    rows = []
    for i, res in enumerate(component["residues"]):
        key = (component["chain_id"], res.id)
        buried = max(0.0, sasa_without.get(key, 0.0) - sasa_with.get(key, 0.0))
        aa3 = res.get_resname().strip()
        aa = AA3_TO_1[aa3]
        sasa = sasa_with.get(key, float("nan"))
        rasa = 100.0 * sasa / TIEN_MAXASA[aa3] if sasa == sasa else float("nan")
        ca = res["CA"].get_coord()
        rows.append(
            {
                "chain_id": component["chain_id"],
                "role": component["role"],
                "pdb_resseq": int(res.id[1]),
                "uniprot_pos": component["uniprot_map"].get(i, ""),
                "aa": aa,
                "sasa_A2": round(float(sasa), 3),
                "delta_sasa_A2": round(float(buried), 3),
                "rasa_pct": round(float(rasa), 2),
                "ca_x": round(float(ca[0]), 3),
                "ca_y": round(float(ca[1]), 3),
                "ca_z": round(float(ca[2]), 3),
            }
        )
    return rows


def main() -> None:
    uniprot = fetch_uniprot()
    parser = MMCIFParser(QUIET=True)
    structures = {}
    metas = {}
    audits = {}
    assigned_by = {}
    missing_rows = []
    summary_rows = []
    for pdb_id in PDB_IDS:
        cif = download(f"https://files.rcsb.org/download/{pdb_id}.cif", CACHE / f"{pdb_id}.cif")
        structures[pdb_id] = parser.get_structure(pdb_id, str(cif))
        metas[pdb_id] = rcsb_meta(pdb_id)
        audits[pdb_id] = parse_mmcif_audit(cif)
        assigned = assign_chains(structures[pdb_id][0], uniprot)
        assigned_by[pdb_id] = assigned
        pdb_muts: list[str] = []
        for comp in assigned:
            ch = comp["chain_id"]
            ginfo = audits[pdb_id]["chain_gaps"].get(ch)
            if ginfo is None:
                rmin, rmax, n_obs, n_gap = internal_missing(comp["residues"])
                ginfo = {
                    "seqres_length": len(comp["sequence"]),
                    "n_observed_residues": n_obs,
                    "label_seq_min": rmin,
                    "label_seq_max": rmax,
                    "n_internal_missing": n_gap,
                    "n_terminal_missing": 0,
                }
            c_bounds = audits[pdb_id]["construct_bounds"].get(ch, ("", ""))
            up_seq = uniprot.get(comp["role"], "")
            seq_diffs = sequence_mismatches_vs_uniprot(comp, up_seq)
            cif_diffs = audits[pdb_id]["chain_diffs"].get(ch, [])
            merged_diffs = list(dict.fromkeys(cif_diffs + [m for m in seq_diffs if not any(m in d for d in cif_diffs)]))
            if merged_diffs:
                pdb_muts.append(f"{comp['role']}({ch}):{','.join(merged_diffs)}")
            missing_rows.append(
                {
                    "pdb_id": pdb_id,
                    "chain_id": ch,
                    "role": comp["role"],
                    "identity_to_best_uniprot": comp["identity"],
                    "seqres_length": ginfo["seqres_length"],
                    "n_observed_residues": ginfo["n_observed_residues"],
                    "label_seq_min": ginfo["label_seq_min"],
                    "label_seq_max": ginfo["label_seq_max"],
                    "n_internal_missing": ginfo["n_internal_missing"],
                    "n_terminal_missing": ginfo["n_terminal_missing"],
                    "construct_uniprot_min": c_bounds[0],
                    "construct_uniprot_max": c_bounds[1],
                    "substitutions_vs_uniprot": "; ".join(merged_diffs),
                }
            )
        summary_rows.append(
            {
                "pdb_id": pdb_id,
                **metas[pdb_id],
                "n_polymer_chains_used": len(assigned),
                "roles": ", ".join(sorted({c["role"] for c in assigned})),
                "n_stripped_glycans": audits[pdb_id]["n_stripped_glycans"],
                "engineered_or_variant_substitutions": "; ".join(pdb_muts),
            }
        )
        print(pdb_id, metas[pdb_id]["resolution_A"], "glycans:", audits[pdb_id]["n_stripped_glycans"], [(c["chain_id"], c["role"], c["n_residues"], c["identity"]) for c in assigned])

    # ----- 22PL ternary ablation -----
    a22 = assigned_by["22PL"]
    il31 = pick_role(a22, "IL31")
    ra = pick_role(a22, "IL31RA")
    osmr = pick_role(a22, "OSMR")
    trio = {il31["chain_id"]: il31["residues"], ra["chain_id"]: ra["residues"], osmr["chain_id"]: osmr["residues"]}
    sasa_full = residue_sasa(trio)
    sasa_no_osmr = residue_sasa({il31["chain_id"]: il31["residues"], ra["chain_id"]: ra["residues"]})
    sasa_no_ra = residue_sasa({il31["chain_id"]: il31["residues"], osmr["chain_id"]: osmr["residues"]})
    sasa_no_il31 = residue_sasa({ra["chain_id"]: ra["residues"], osmr["chain_id"]: osmr["residues"]})
    sasa_il31 = residue_sasa({il31["chain_id"]: il31["residues"]})
    sasa_ra = residue_sasa({ra["chain_id"]: ra["residues"]})
    sasa_osmr = residue_sasa({osmr["chain_id"]: osmr["residues"]})

    def pair_ablation(name: str, left: dict[str, Any], right: dict[str, Any], sasa_without_right_partner: dict, sasa_without_left_partner: dict) -> dict[str, Any]:
        """Interface of left with right inside the ternary complex.

        Burial of left by right is SASA(left when right is absent) minus SASA(left in the full ternary).
        The symmetric term is computed on right. The other chain stays in both calculations.
        """
        keys_l = keys_for(left)
        keys_r = keys_for(right)
        bl = sum(max(0.0, sasa_without_right_partner.get(k, 0.0) - sasa_full.get(k, 0.0)) for k in keys_l)
        br = sum(max(0.0, sasa_without_left_partner.get(k, 0.0) - sasa_full.get(k, 0.0)) for k in keys_r)
        return {
            "interface": name,
            "chain_a": left["chain_id"],
            "role_a": left["role"],
            "chain_b": right["chain_id"],
            "role_b": right["role"],
            "buried_area_A2": round(0.5 * (bl + br), 2),
            "burial_side_a_A2": round(bl, 2),
            "burial_side_b_A2": round(br, 2),
            "context": "ternary coordinate ablation",
        }

    interface_rows = [
        # Removing IL31RA measures how IL31RA buries IL31. Removing IL31 measures how IL31 buries IL31RA.
        pair_ablation("IL31-IL31RA site 2", il31, ra, sasa_no_ra, sasa_no_il31),
        pair_ablation("IL31-OSMR site 3", il31, osmr, sasa_no_osmr, sasa_no_il31),
        pair_ablation("IL31RA-OSMR receptor contact", ra, osmr, sasa_no_osmr, sasa_no_ra),
    ]
    # Also the isolated pairwise BSA, which removes the third chain entirely before the difference.
    pairwise_isolated = [
        ("IL31-IL31RA isolated pair", il31, ra, sasa_il31, sasa_ra, residue_sasa({il31["chain_id"]: il31["residues"], ra["chain_id"]: ra["residues"]})),
        ("IL31-OSMR isolated pair", il31, osmr, sasa_il31, sasa_osmr, residue_sasa({il31["chain_id"]: il31["residues"], osmr["chain_id"]: osmr["residues"]})),
        ("IL31RA-OSMR isolated pair", ra, osmr, sasa_ra, sasa_osmr, residue_sasa({ra["chain_id"]: ra["residues"], osmr["chain_id"]: osmr["residues"]})),
    ]
    for name, left, right, alone_l, alone_r, together in pairwise_isolated:
        area = buried_area(alone_l, alone_r, together, keys_for(left), keys_for(right))
        interface_rows.append(
            {
                "interface": name,
                "chain_a": left["chain_id"],
                "role_a": left["role"],
                "chain_b": right["chain_id"],
                "role_b": right["role"],
                "buried_area_A2": round(area, 2),
                "burial_side_a_A2": "",
                "burial_side_b_A2": "",
                "context": "pairwise subcomplex",
            }
        )

    hotspot_rows = []
    # Partner-attributed burial on each chain: sum of the two partners' contributions is not additive
    # with the third body, so each row records burial by a named partner.
    partner_sasa = {
        ("IL31", "OSMR"): sasa_no_osmr,
        ("IL31", "IL31RA"): sasa_no_ra,
        ("IL31RA", "IL31"): sasa_no_il31,
        ("IL31RA", "OSMR"): sasa_no_il31,
        ("OSMR", "IL31"): sasa_no_ra,
        ("OSMR", "IL31RA"): sasa_no_osmr,
    }
    # The removal dictionaries above remove one chain, so they attribute that chain's effect
    # to both remaining chains. Record that explicitly.
    attribution = [
        (il31, "buried_by_OSMR", sasa_no_osmr),
        (il31, "buried_by_IL31RA", sasa_no_ra),
        (ra, "buried_by_OSMR", sasa_no_osmr),
        (ra, "buried_by_IL31", sasa_no_il31),
        (osmr, "buried_by_IL31", sasa_no_il31),
        (osmr, "buried_by_IL31RA", sasa_no_ra),
    ]
    # ra buried_by_IL31 should use the complex without IL31, which is sasa_no_il31. That same
    # dictionary also lacks IL31, so it measures burial of RA and OSMR by IL31. Correct.
    # ra buried_by_OSMR is sasa_no_osmr, which still contains IL31 and RA. Correct.
    for comp, label, without in attribution:
        for row in delta_table(comp, sasa_full, without):
            row["partner_ablation"] = label
            row["pdb_id"] = "22PL"
            hotspot_rows.append(row)

    # PLCA mapping
    clin_path = RESULTS / "clinvar_uniprot_variants.csv"
    plca_rows = []
    if clin_path.exists():
        clin = pd.read_csv(clin_path)
        role_by_gene = {"OSMR": osmr, "IL31RA": ra}
        other_coords = {
            "OSMR": np.vstack([chain_coords(il31["residues"]), chain_coords(ra["residues"])]),
            "IL31RA": np.vstack([chain_coords(il31["residues"]), chain_coords(osmr["residues"])]),
        }
        for _, var in clin.iterrows():
            if var.get("verification_status") != "verified":
                continue
            if var["gene"] not in role_by_gene:
                continue
            comp = role_by_gene[var["gene"]]
            try:
                upos = int(var["uniprot_pos"])
            except (TypeError, ValueError):
                continue
            inv = {up: i for i, up in comp["uniprot_map"].items()}
            modeled = sorted(comp["uniprot_map"].values())
            c_min, c_max = audits["22PL"]["construct_bounds"].get(comp["chain_id"], ("", ""))
            if upos not in inv:
                in_construct = isinstance(c_min, int) and isinstance(c_max, int) and c_min <= upos <= c_max
                mstatus = "unmodeled_loop_within_construct" if in_construct else "truncated_from_expressed_construct"
                plca_rows.append(
                    {
                        "gene": var["gene"],
                        "clinvar_protein_change": var.get("clinvar_protein_change", ""),
                        "clinvar_clinical_significance": var.get("clinvar_clinical_significance", ""),
                        "uniprot_pos": upos,
                        "uniprot_domain": var.get("uniprot_domain", ""),
                        "pdb_id": "22PL",
                        "mapping_status": mstatus,
                        "expressed_construct_min": c_min,
                        "expressed_construct_max": c_max,
                        "modeled_uniprot_min": min(modeled) if modeled else "",
                        "modeled_uniprot_max": max(modeled) if modeled else "",
                        "rasa_pct": float("nan"),
                        "min_distance_to_other_chains_A": float("nan"),
                    }
                )
                continue
            res = comp["residues"][inv[upos]]
            key = (comp["chain_id"], res.id)
            sasa = sasa_full[key]
            aa3 = res.get_resname().strip()
            tree = cKDTree(other_coords[var["gene"]])
            plca_rows.append(
                {
                    "gene": var["gene"],
                    "clinvar_protein_change": var.get("clinvar_protein_change", ""),
                    "uniprot_pos": upos,
                    "pdb_id": "22PL",
                    "chain_id": comp["chain_id"],
                    "pdb_resseq": int(res.id[1]),
                    "aa": AA3_TO_1[aa3],
                    "mapping_status": "modeled",
                    "modeled_uniprot_min": min(modeled),
                    "modeled_uniprot_max": max(modeled),
                    "rasa_pct": round(100.0 * sasa / TIEN_MAXASA[aa3], 2),
                    "sasa_A2": round(sasa, 3),
                    "min_distance_to_other_chains_A": round(min_dist(res, other_coords[var["gene"]], tree), 3),
                }
            )

    # ----- IL-4R epitope comparison: 24WD, 6WGL, 3BPN -----
    def antigen_and_binders(pdb_id: str, antigen_role: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        assigned = assigned_by[pdb_id]
        antigens = [c for c in assigned if c["role"] == antigen_role]
        if not antigens:
            return None, [c for c in assigned if c["n_residues"] >= 8]
        antigen = max(antigens, key=lambda c: c["n_residues"])
        partners = [c for c in assigned if c is not antigen and c["n_residues"] >= 8]
        return antigen, partners

    def interface_record(pdb_id: str, antigen: dict[str, Any], binders: list[dict[str, Any]], binder_name: str) -> dict[str, Any]:
        groups = {antigen["chain_id"]: antigen["residues"]}
        for b in binders:
            groups[b["chain_id"]] = b["residues"]
        sasa_c = residue_sasa(groups)
        sasa_ag = residue_sasa({antigen["chain_id"]: antigen["residues"]})
        binder_groups = {b["chain_id"]: b["residues"] for b in binders}
        sasa_b = residue_sasa(binder_groups)
        area = buried_area(sasa_ag, sasa_b, sasa_c, keys_for(antigen), [k for b in binders for k in keys_for(b)])
        seq = "".join(b["sequence"] for b in binders)
        mw = peptide_mw(seq)
        partner = chain_coords([r for b in binders for r in b["residues"]])
        contacts = uniprot_contacts(antigen, partner)
        return {
            "pdb_id": pdb_id,
            "binder_name": binder_name,
            "antigen_role": antigen["role"],
            "binder_chains": ",".join(b["chain_id"] for b in binders),
            "binder_length_aa": len(seq),
            "binder_mw_da": mw,
            "interface_area_A2": round(area, 2),
            "area_per_kda": round(area / (mw / 1000.0), 2) if mw else float("nan"),
            "n_antigen_contacts_4_5A": len(contacts),
            "contact_uniprot_positions": " ".join(str(x) for x in sorted(contacts)),
            "binder_sequence": seq,
            "note": "co-complex",
        }, contacts

    il4r_contacts: dict[str, set[int]] = {}
    binder_rows = []
    for pdb_id, name in [
        ("24WD", "Binder-82-O32-M2 (apo crystallization construct)"),
        ("6WGL", "dupilumab Fab"),
        ("3BPN", "IL-4 cytokine"),
        ("3BPO", "IL-13 cytokine"),
    ]:
        antigen, binders = antigen_and_binders(pdb_id, "IL4R")
        if antigen is None:
            seq = "".join(b["sequence"] for b in binders)
            binder_rows.append(
                {
                    "pdb_id": pdb_id,
                    "binder_name": name,
                    "antigen_role": "",
                    "binder_chains": ",".join(b["chain_id"] for b in binders),
                    "binder_length_aa": len(seq),
                    "binder_mw_da": peptide_mw(seq),
                    "interface_area_A2": float("nan"),
                    "area_per_kda": float("nan"),
                    "n_antigen_contacts_4_5A": 0,
                    "contact_uniprot_positions": "",
                    "binder_sequence": seq,
                    "note": "Deposited apo crystal structure of surface-engineered crystallization construct Binder-82-O32-M2 without IL-4R chain. Epitope contacts and buried area are undefined.",
                }
            )
            continue
        if pdb_id == "3BPN":
            il4_only = [c for c in binders if c["role"] == "IL4"]
            rec, contacts = interface_record(pdb_id, antigen, il4_only, "IL-4")
            binder_rows.append(rec)
            il4r_contacts["3BPN_IL4"] = contacts
            rec2, _contacts2 = interface_record(pdb_id, antigen, binders, "IL-4 plus IL-13RA1")
            binder_rows.append(rec2)
        elif pdb_id == "3BPO":
            il13_only = [c for c in binders if c["role"] == "IL13"]
            rec, contacts = interface_record(pdb_id, antigen, il13_only, "IL-13 (3BPO)")
            binder_rows.append(rec)
            il4r_contacts["3BPO_IL13"] = contacts
            rec2, _contacts2 = interface_record(pdb_id, antigen, binders, "IL-13 plus IL-13RA1")
            binder_rows.append(rec2)
        else:
            rec, contacts = interface_record(pdb_id, antigen, binders, name)
            binder_rows.append(rec)
            il4r_contacts[pdb_id] = contacts

    il4r_sets = dict(il4r_contacts)
    il4r_comp = {pid: pick_role(assigned_by[pid], "IL4R") for pid in ("6WGL", "3BPN", "3BPO")}
    jaccard_rows = []
    names = list(il4r_sets)
    for i, na in enumerate(names):
        for nb in names[i + 1 :]:
            pa = na.split("_")[0]
            pb = nb.split("_")[0]
            sup = superpose(il4r_comp[pa]["residues"], il4r_comp[pa]["uniprot_map"], il4r_comp[pb]["residues"], il4r_comp[pb]["uniprot_map"])
            shared = il4r_sets[na] & il4r_sets[nb]
            # UniProt P24394 signal peptide is residues 1-25; mature numbering = precursor - 25.
            shared_mature = sorted(x - 25 for x in shared if x > 25)
            jaccard_rows.append(
                {
                    "antigen": "IL4R",
                    "epitope_a": na,
                    "epitope_b": nb,
                    "n_a": len(il4r_sets[na]),
                    "n_b": len(il4r_sets[nb]),
                    "n_shared": len(shared),
                    "jaccard": jaccard(il4r_sets[na], il4r_sets[nb]),
                    "shared_uniprot_positions": " ".join(str(x) for x in sorted(shared)),
                    "shared_mature_positions": " ".join(str(x) for x in shared_mature),
                    "rmsd_global_A": sup["rmsd_global_A"],
                    "rmsd_core_A": sup["rmsd_core_A"],
                    "n_core_le2A": sup["n_core_le2A"],
                    "n_common_ca": sup["n_common_ca"],
                    "core_guard": "NaN if fewer than 40 C-alpha atoms remain within 2.0 A",
                    "note": "both epitopes are present in the deposited coordinates; mature IL-4Ra index = UniProt P24394 precursor - 25",
                }
            )
    for other in il4r_sets:
        jaccard_rows.append(
            {
                "antigen": "IL4R",
                "epitope_a": "24WD",
                "epitope_b": other,
                "n_a": 0,
                "n_b": len(il4r_sets[other]),
                "n_shared": 0,
                "jaccard": float("nan"),
                "shared_uniprot_positions": "",
                "shared_mature_positions": "",
                "rmsd_global_A": float("nan"),
                "rmsd_core_A": float("nan"),
                "n_core_le2A": 0,
                "n_common_ca": 0,
                "core_guard": "NaN because 24WD has no IL-4R chain to superpose",
                "note": "24WD is the apo mini-protein crystallization construct (Binder-82-O32-M2) without IL-4R. Epitope Jaccard is undefined, not zero.",
            }
        )

    # ----- IL-13 antibodies versus 3BPO human IL-13/IL-4Ra/IL-13Ra1 ternary complex (+ 3BPN cross-cytokine guard) -----
    il13_sets = {}
    il13_fab_coords = {}
    for pdb_id, name in [("4I77", "lebrikizumab Fab"), ("5L6Y", "tralokinumab Fab")]:
        antigen, binders = antigen_and_binders(pdb_id, "IL13")
        rec, contacts = interface_record(pdb_id, antigen, binders, name)
        binder_rows.append(rec)
        il13_sets[pdb_id] = contacts
        il13_fab_coords[pdb_id] = chain_coords([r for b in binders for r in b["residues"]])
    il13_comp = {pid: pick_role(assigned_by[pid], "IL13") for pid in ("4I77", "5L6Y", "3BPO")}
    sup_fabs = superpose(il13_comp["4I77"]["residues"], il13_comp["4I77"]["uniprot_map"], il13_comp["5L6Y"]["residues"], il13_comp["5L6Y"]["uniprot_map"])
    shared_il13 = il13_sets["4I77"] & il13_sets["5L6Y"]
    il13_rows = [
        {
            "comparison": "lebrikizumab vs tralokinumab on IL-13",
            "reference_pdb": "4I77_vs_5L6Y",
            "n_antibody": len(il13_sets["4I77"]),
            "n_receptor_site": len(il13_sets["5L6Y"]),
            "n_shared": len(shared_il13),
            "jaccard": jaccard(il13_sets["4I77"], il13_sets["5L6Y"]),
            "shared_uniprot_positions": " ".join(str(x) for x in sorted(shared_il13)),
            "rmsd_global_A": sup_fabs["rmsd_global_A"],
            "rmsd_core_A": sup_fabs["rmsd_core_A"],
            "n_core_le2A": sup_fabs["n_core_le2A"],
            "n_common_ca": sup_fabs["n_common_ca"],
            "steric_site": "Fab_vs_Fab",
            "n_fab_receptor_clashes_2_5A": 0,
            "coordinate_transfer": "direct_same_cytokine_superposition",
        }
    ]
    # Direct human IL-13 ternary receptor sites from PDB 3BPO (LaPorte et al. Cell 2008, 3.0 A)
    il13_3bpo = il13_comp["3BPO"]
    il4r_3bpo = pick_role(assigned_by["3BPO"], "IL4R")
    il13ra1_3bpo = pick_role(assigned_by["3BPO"], "IL13RA1")
    il4r_3bpo_coords = chain_coords(il4r_3bpo["residues"])
    il13ra1_3bpo_coords = chain_coords(il13ra1_3bpo["residues"])
    site_3bpo_il4r = uniprot_contacts(il13_3bpo, il4r_3bpo_coords)
    site_3bpo_il13ra1 = uniprot_contacts(il13_3bpo, il13ra1_3bpo_coords)
    for pdb_id, label in [("4I77", "lebrikizumab"), ("5L6Y", "tralokinumab")]:
        epi = il13_sets[pdb_id]
        # Superpose mobile Fab-bound IL-13 onto reference 3BPO IL-13 (same human IL-13 sequence)
        sup_3bpo = superpose(il13_3bpo["residues"], il13_3bpo["uniprot_map"], il13_comp[pdb_id]["residues"], il13_comp[pdb_id]["uniprot_map"])
        clashes_il4r = count_steric_clashes(il13_fab_coords[pdb_id], sup_3bpo["rot"], sup_3bpo["tran"], il4r_3bpo_coords)
        clashes_il13ra1 = count_steric_clashes(il13_fab_coords[pdb_id], sup_3bpo["rot"], sup_3bpo["tran"], il13ra1_3bpo_coords)
        for site_name, rec_site, clashes in [
            ("IL4R", site_3bpo_il4r, clashes_il4r),
            ("IL13RA1", site_3bpo_il13ra1, clashes_il13ra1),
        ]:
            sh = epi & rec_site
            il13_rows.append(
                {
                    "comparison": f"{label} ({pdb_id}) vs 3BPO {site_name} site on IL-13",
                    "reference_pdb": "3BPO",
                    "n_antibody": len(epi),
                    "n_receptor_site": len(rec_site),
                    "n_shared": len(sh),
                    "jaccard": jaccard(epi, rec_site),
                    "shared_uniprot_positions": " ".join(str(x) for x in sorted(sh)),
                    "rmsd_global_A": sup_3bpo["rmsd_global_A"],
                    "rmsd_core_A": sup_3bpo["rmsd_core_A"],
                    "n_core_le2A": sup_3bpo["n_core_le2A"],
                    "n_common_ca": sup_3bpo["n_common_ca"],
                    "steric_site": site_name,
                    "n_fab_receptor_clashes_2_5A": clashes,
                    "coordinate_transfer": "direct_3BPO_human_IL13_superposition",
                }
            )

    # Also retain the negative cross-cytokine guard test: IL-13 onto IL-4 in 3BPN (<40 core atoms -> withheld).
    il4 = pick_role(assigned_by["3BPN"], "IL4")
    il4r = pick_role(assigned_by["3BPN"], "IL4R")
    il13ra1 = pick_role(assigned_by["3BPN"], "IL13RA1")
    il13_ref = il13_comp["4I77"]
    ident_cyto, cyto_map = align_to_uniprot(il13_ref["sequence"], il4["sequence"])
    il4_index_map = {i: i + 1 for i in range(len(il4["residues"]))}
    il13_to_il4_label = {i: cyto_map[i] for i in cyto_map}
    sup_cyto = superpose(il4["residues"], il4_index_map, il13_ref["residues"], il13_to_il4_label)
    coord_il4r: set[int] = set()
    coord_il13ra1: set[int] = set()
    if sup_cyto["n_core_le2A"] >= CORE_MIN_ATOMS and sup_cyto["rot"] is not None:
        coord_il4r = transformed_contacts(il13_ref, sup_cyto["rot"], sup_cyto["tran"], chain_coords(il4r["residues"]))
        coord_il13ra1 = transformed_contacts(il13_ref, sup_cyto["rot"], sup_cyto["tran"], chain_coords(il13ra1["residues"]))
    for pdb_id, label in [("4I77", "lebrikizumab"), ("5L6Y", "tralokinumab")]:
        epi = il13_sets[pdb_id]
        for site_name, coord_site in [("IL4R", coord_il4r), ("IL13RA1", coord_il13ra1)]:
            il13_rows.append(
                {
                    "comparison": f"{label} cross-cytokine guard vs 3BPN IL-4/{site_name}",
                    "reference_pdb": "3BPN",
                    "n_antibody": len(epi),
                    "n_receptor_site": len(coord_site) if sup_cyto["n_core_le2A"] >= CORE_MIN_ATOMS else 0,
                    "n_shared": len(epi & coord_site) if sup_cyto["n_core_le2A"] >= CORE_MIN_ATOMS else 0,
                    "jaccard": jaccard(epi, coord_site) if sup_cyto["n_core_le2A"] >= CORE_MIN_ATOMS else float("nan"),
                    "shared_uniprot_positions": "",
                    "rmsd_global_A": sup_cyto["rmsd_global_A"],
                    "rmsd_core_A": sup_cyto["rmsd_core_A"],
                    "n_core_le2A": sup_cyto["n_core_le2A"],
                    "n_common_ca": sup_cyto["n_common_ca"],
                    "il4_il13_sequence_identity": round(ident_cyto, 3),
                    "steric_site": site_name,
                    "n_fab_receptor_clashes_2_5A": 0,
                    "coordinate_transfer": "applied" if sup_cyto["n_core_le2A"] >= CORE_MIN_ATOMS else "withheld_core_below_40",
                }
            )

    pd.DataFrame(summary_rows).to_csv(RESULTS / "pdb_structure_summary.csv", index=False)
    pd.DataFrame(missing_rows).to_csv(RESULTS / "pdb_missing_residues.csv", index=False)
    pd.DataFrame(interface_rows).to_csv(RESULTS / "pdb_22pl_interface_areas.csv", index=False)
    pd.DataFrame(hotspot_rows).to_csv(RESULTS / "pdb_22pl_residue_deltasasa.csv", index=False)
    pd.DataFrame(plca_rows).to_csv(RESULTS / "pdb_plca_variant_mapping.csv", index=False)
    pd.DataFrame(jaccard_rows).to_csv(RESULTS / "pdb_il4r_epitope_jaccard.csv", index=False)
    pd.DataFrame(il13_rows).to_csv(RESULTS / "pdb_il13_epitope_jaccard.csv", index=False)
    pd.DataFrame(binder_rows).to_csv(RESULTS / "pdb_binder_interfaces.csv", index=False)
    print("interfaces")
    print(pd.DataFrame(interface_rows)[["interface", "buried_area_A2", "context"]].to_string(index=False))
    print("IL4R jaccard")
    print(pd.DataFrame(jaccard_rows)[["epitope_a", "epitope_b", "jaccard", "n_shared", "rmsd_core_A", "n_core_le2A"]].to_string(index=False))
    print("IL13")
    print(pd.DataFrame(il13_rows)[["comparison", "jaccard"]].to_string(index=False))


if __name__ == "__main__":
    main()
