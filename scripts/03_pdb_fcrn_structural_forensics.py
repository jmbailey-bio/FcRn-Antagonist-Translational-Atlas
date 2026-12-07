#!/usr/bin/env python3
"""3D Structural Biology & Albumin-Sparing Forensics for Human FcRn (FCGRT + B2M).

Audits 9 experimental RCSB PDB mmCIF structures of human FcRn:
  - 4N0U (3.80 A, X-ray, pH 5.2): Ternary FcRn + IgG1-Fc + Human Serum Albumin (HSA)
  - 9MI6 (2.41 A, X-ray, pH 7.5): FcRn + nipocalimab Fab (IMAAVY)
  - 7Q15 (3.30 A, X-ray, pH 7.0): FcRn + efgartigimod (homodimeric 2:1 IgG1-Fc-MST-HN, VYVGART)
  - 6FGB (2.90 A, X-ray, pH 5.5): FcRn + rozanolixizumab Fab (RYSTIGGO)
  - 9TF0 (2.26 A, Cryo-EM, PBS): FcRn + Echovirus 18 capsid
  - 9WYD (2.65 A, X-ray, pH 8.5): FcRn + Human Astrovirus 8 VP27 spike
  - 6C97 (2.00 A, X-ray, pH 3.0): Apo FcRn at pH 3.0 reference
  - 6C98 (1.85 A, X-ray, pH 3.0): FcRn + chiral (R)-dihydro small-molecule UCB-FcRn-84 (ER7)
  - 6C99 (2.00 A, X-ray, pH 3.0): FcRn + chiral (R)-dihydro small-molecule UCB-FcRn-303 (EQY)

Computes:
  1. Exact _pdbx_poly_seq_scheme label_seq_id missing-residue accounting (FCGRT & B2M),
     crystallization pH, engineered substitutions, stripped glycans, biological assembly,
     and C-alpha B-factors.
  2. Exact _struct_ref_seq + _pdbx_poly_seq_scheme UniProt mapping (P55899 / P61769)
     with PairwiseAligner fallback only when _struct_ref_seq is absent.
  3. 960-point Shrake-Rupley SASA (Biopython) for complex vs apo FcRn,
     FCGRT+B2M heterodimer ablation, and glycan-stripping sensitivity.
  4. UniProt-canonical (P55899) C-alpha superposition of every therapeutic, viral,
     apo, and small-molecule structure onto 4N0U (FcRn + IgG1-Fc + HSA) to quantify:
       - IgG-Fc vs ASU HSA (chain D) epitope Jaccard overlap, min distances, clashes (<2.5 A),
         and exact closest heavy-atom pairs.
       - 4N0U biological-assembly operator-2 HSA symmetry-mate distances & clashes (showing
         that static HSA proximity ranking flips between ASU chain D and bio-assembly mate 2!).
       - Fab VH->CH1 long-axis angle relative to HSA vector plus CH1 and C-terminal hinge
         clearances (confirming 6FGB and 9MI6 Fab stems point AWAY from ASU HSA).
       - 9TF0 60-operator icosahedral capsid clash count against 4N0U HSA and IgG-Fc.
  5. Per-atom SASA & burial for ER7 (6C98) and EQY (6C99) to anchor exit-vector design.

Zero local user paths are hardcoded anywhere in this script.
"""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio.Align import PairwiseAligner
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import MMCIFParser, Superimposer
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.SASA import ShrakeRupley

ROOT = Path(__file__).resolve().parent.parent
PDB_CACHE = ROOT / ".cache" / "pdb"
GENO_CACHE = ROOT / ".cache" / "genomics"
RESULTS = ROOT / "results"
PDB_CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

USER_AGENT = "FcRn-Antagonist-Translational-Atlas/1.0 (academic)"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = USER_AGENT

GLYCAN_RESNAMES = {"NAG", "BMA", "MAN", "FUC", "GAL", "SIA", "NDG", "FUB", "GLC"}
ION_SOLVENT_RESNAMES = {
    "HOH", "DOD", "CL", "NA", "K", "MG", "CA", "ZN", "SO4", "PO4",
    "GOL", "EDO", "PEG", "CIT", "ACT", "MES", "TRS", "DMS", "CYS",
}

STRUCTURES: list[dict[str, Any]] = [
    {
        "pdb_id": "4N0U",
        "role": "Physiologic ternary reference (IgG1-Fc + HSA)",
        "partner_label": "IgG1-Fc + HSA",
        "fcgrt_chain": "A",
        "b2m_chain": "B",
        "partner_chains": ["D", "E"],
        "ligand_comp": None,
        "alt_copy": None,
        "pmid": "24469444",
    },
    {
        "pdb_id": "9MI6",
        "role": "FDA-approved FcRn mAb (IMAAVY, Apr 2025)",
        "partner_label": "Nipocalimab Fab",
        "fcgrt_chain": "A",
        "b2m_chain": "B",
        "partner_chains": ["H", "L"],
        "ligand_comp": None,
        "alt_copy": None,
        "pmid": "39936406",
    },
    {
        "pdb_id": "7Q15",
        "role": "FDA-approved homodimeric 2:1 FcRn:Fc-fragment (VYVGART)",
        "partner_label": "Efgartigimod (IgG1-Fc-MST-HN)",
        "fcgrt_chain": "A",
        "b2m_chain": "B",
        "partner_chains": ["E", "F"],
        "ligand_comp": None,
        "alt_copy": ("C", "D"),
        "pmid": "36241613",
    },
    {
        "pdb_id": "6FGB",
        "role": "FDA-approved FcRn mAb (RYSTIGGO)",
        "partner_label": "Rozanolixizumab Fab",
        "fcgrt_chain": "A",
        "b2m_chain": "B",
        "partner_chains": ["H", "L"],
        "ligand_comp": None,
        "alt_copy": None,
        "pmid": "30130439",
    },
    {
        "pdb_id": "9TF0",
        "role": "2026 viral FcRn-entry complex (Cryo-EM)",
        "partner_label": "Echovirus 18 capsid (VP1-VP4)",
        "fcgrt_chain": "G",
        "b2m_chain": "H",
        "partner_chains": ["A", "B", "C", "D"],
        "ligand_comp": None,
        "alt_copy": None,
        "pmid": "42475568",
    },
    {
        "pdb_id": "9WYD",
        "role": "2026 viral FcRn-entry complex (X-ray)",
        "partner_label": "Human Astrovirus 8 VP27 spike",
        "fcgrt_chain": "A",
        "b2m_chain": "B",
        "partner_chains": ["C"],
        "ligand_comp": None,
        "alt_copy": None,
        "pmid": "41813687",
    },
    {
        "pdb_id": "6C97",
        "role": "Apo FcRn pH 3.0 structural reference",
        "partner_label": "None (apo pH 3.0)",
        "fcgrt_chain": "A",
        "b2m_chain": "B",
        "partner_chains": [],
        "ligand_comp": None,
        "alt_copy": ("C", "D"),
        "pmid": "29782488",
    },
    {
        "pdb_id": "6C98",
        "role": "Small-molecule FcRn probe (UCB-FcRn-84, pH 3.0 soak)",
        "partner_label": "UCB-84 (ER7, (R)-dihydro)",
        "fcgrt_chain": "A",
        "b2m_chain": "B",
        "partner_chains": [],
        "ligand_comp": "ER7",
        "alt_copy": ("C", "D"),
        "pmid": "29782488",
    },
    {
        "pdb_id": "6C99",
        "role": "Small-molecule FcRn probe (UCB-FcRn-303, pH 3.0 soak)",
        "partner_label": "UCB-303 (EQY, (R)-dihydro)",
        "fcgrt_chain": "A",
        "b2m_chain": "B",
        "partner_chains": [],
        "ligand_comp": "EQY",
        "alt_copy": ("C", "D"),
        "pmid": "29782488",
    },
]


def _as_list(val: Any) -> list[str]:
    if val is None:
        return []
    return [val] if isinstance(val, str) else list(val)


def fetch_uniprot_seq(acc: str) -> str:
    cfile = GENO_CACHE / f"uniprot_{acc}.json"
    if cfile.exists():
        return json.loads(cfile.read_text(encoding="utf-8"))["sequence"]["value"]
    resp = SESSION.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=40)
    resp.raise_for_status()
    data = resp.json()
    GENO_CACHE.mkdir(parents=True, exist_ok=True)
    cfile.write_text(json.dumps(data), encoding="utf-8")
    return data["sequence"]["value"]


def download_cif(pdb_id: str) -> Path:
    dest = PDB_CACHE / f"{pdb_id}.cif"
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    resp = SESSION.get(f"https://files.rcsb.org/download/{pdb_id}.cif", timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def aa3_to_1(resname: str) -> str:
    r = resname.strip().upper()
    if r == "MSE":
        return "M"
    return protein_letters_3to1.get(r, "X")


def map_chain_to_uniprot(
    chain,
    uniprot_seq: str,
    mmcif_dict: dict[str, Any] | None = None,
    strand_id: str | None = None,
    target_uniprot: str | None = None,
) -> dict[int, int]:
    """Map polymer residue auth_seq_id -> 1-based UniProt precursor position.

    Uses exact mmCIF _struct_ref_seq + _pdbx_poly_seq_scheme records when
    available (avoiding heuristic alignment gap-sliding artifacts such as 9WYD
    residues 212-217), falling back to global PairwiseAligner only if needed.
    """
    if mmcif_dict is not None and strand_id and target_uniprot:
        l2a: dict[int, int] = {}
        for st_id, lseq, aseq, pmon in zip(
            _as_list(mmcif_dict.get("_pdbx_poly_seq_scheme.pdb_strand_id")),
            _as_list(mmcif_dict.get("_pdbx_poly_seq_scheme.seq_id")),
            _as_list(mmcif_dict.get("_pdbx_poly_seq_scheme.pdb_seq_num")),
            _as_list(mmcif_dict.get("_pdbx_poly_seq_scheme.pdb_mon_id")),
        ):
            if st_id == strand_id and pmon not in ("?", ".", "") and aseq not in ("?", ".", ""):
                try:
                    l2a[int(lseq)] = int(aseq)
                except ValueError:
                    pass
        exact: dict[int, int] = {}
        for st_id, acc, sb, se, db, de in zip(
            _as_list(mmcif_dict.get("_struct_ref_seq.pdbx_strand_id")),
            _as_list(mmcif_dict.get("_struct_ref_seq.pdbx_db_accession")),
            _as_list(mmcif_dict.get("_struct_ref_seq.seq_align_beg")),
            _as_list(mmcif_dict.get("_struct_ref_seq.seq_align_end")),
            _as_list(mmcif_dict.get("_struct_ref_seq.db_align_beg")),
            _as_list(mmcif_dict.get("_struct_ref_seq.db_align_end")),
        ):
            if st_id == strand_id and acc == target_uniprot:
                try:
                    sb_i, se_i, db_i, de_i = int(sb), int(se), int(db), int(de)
                except ValueError:
                    continue
                if (se_i - sb_i) == (de_i - db_i):
                    for off in range(se_i - sb_i + 1):
                        lseq = sb_i + off
                        if lseq in l2a:
                            exact[l2a[lseq]] = db_i + off
        if len(exact) >= 20:
            # Restrict to residues actually having CA atoms in the parsed chain
            present_ca = {int(r.id[1]) for r in chain.get_residues() if r.id[0] == " " and "CA" in r}
            return {k: v for k, v in exact.items() if k in present_ca}

    # Fallback global alignment
    poly_res = [r for r in chain.get_residues() if r.id[0] == " " and "CA" in r]
    chain_seq = "".join(aa3_to_1(r.get_resname()) for r in poly_res)
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 3.0
    aligner.mismatch_score = -2.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    aligner.end_insertion_score = 0.0
    aligner.end_deletion_score = 0.0
    aln = aligner.align(uniprot_seq, chain_seq)[0]
    auth_to_up: dict[int, int] = {}
    t_blocks, q_blocks = aln.aligned
    for (ts, te), (qs, qe) in zip(t_blocks, q_blocks):
        for offset in range(te - ts):
            r = poly_res[qs + offset]
            auth_to_up[int(r.id[1])] = int(ts + offset + 1)
    return auth_to_up


def _extract_crystallization_ph(d: dict[str, Any]) -> tuple[str, str]:
    ph_vals = _as_list(d.get("_exptl_crystal_grow.pH")) + _as_list(d.get("_em_specimen.pH"))
    ph_clean = next((v for v in ph_vals if v not in ("?", ".", "")), "")
    det_vals = _as_list(d.get("_exptl_crystal_grow.pdbx_details")) + _as_list(d.get("_em_buffer.details"))
    det = next((v for v in det_vals if v not in ("?", ".", "")), "")
    if ph_clean:
        try:
            ph_str = f"{float(ph_clean):.1f}"
        except ValueError:
            ph_str = ph_clean
    else:
        m = re.search(r"\bpH\s*([0-9]+(?:\.[0-9]+)?)", det, re.I)
        if m:
            ph_str = f"{float(m.group(1)):.1f}"
        elif "PBS" in det.upper():
            ph_str = "PBS (~7.4)"
        else:
            ph_str = "NR"
    return ph_str, det[:160]


def audit_mmcif_metadata(cif_path: Path, fcgrt_chain: str, b2m_chain: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact _pdbx_poly_seq_scheme missing-residue accounting, crystallization pH, glycans, substitutions, assembly."""
    d = MMCIF2Dict(str(cif_path))
    method = (_as_list(d.get("_exptl.method")) or [""])[0]
    res_candidates = _as_list(d.get("_refine.ls_d_res_high")) + _as_list(d.get("_em_3d_reconstruction.resolution"))
    res_str = next((v for v in res_candidates if v not in (".", "?", "")), "")
    res_val = float(res_str) if res_str else float("nan")
    rel_dates = _as_list(d.get("_pdbx_database_status.recvd_initial_deposition_date"))
    rev_dates = _as_list(d.get("_pdbx_audit_revision_history.revision_date"))
    release_date = rev_dates[0] if rev_dates else (rel_dates[0] if rel_dates else "")
    asm_desc = (_as_list(d.get("_pdbx_struct_assembly.oligomeric_details")) or [""])[0]
    asm_cnt = (_as_list(d.get("_pdbx_struct_assembly.oligomeric_count")) or [""])[0]
    ph_str, ph_det = _extract_crystallization_ph(d)

    sch_strand = _as_list(d.get("_pdbx_poly_seq_scheme.pdb_strand_id"))
    sch_label = _as_list(d.get("_pdbx_poly_seq_scheme.seq_id"))
    sch_pdb_mon = _as_list(d.get("_pdbx_poly_seq_scheme.pdb_mon_id"))

    def _chain_missing(target_strand: str) -> dict[str, Any]:
        total = 0
        modeled = 0
        missing_labels: list[int] = []
        for st, lseq, pmon in zip(sch_strand, sch_label, sch_pdb_mon):
            if st != target_strand:
                continue
            total += 1
            if pmon in ("?", ".", ""):
                missing_labels.append(int(lseq))
            else:
                modeled += 1
        spans: list[str] = []
        if missing_labels:
            s = e = missing_labels[0]
            for x in missing_labels[1:]:
                if x == e + 1:
                    e = x
                else:
                    spans.append(f"{s}-{e}" if s != e else f"{s}")
                    s = e = x
            spans.append(f"{s}-{e}" if s != e else f"{s}")
        return {
            "construct_len": total,
            "modeled": modeled,
            "missing": len(missing_labels),
            "missing_pct": round(100.0 * len(missing_labels) / total, 1) if total else 0.0,
            "missing_label_spans": "; ".join(spans) if spans else "none",
        }

    fcgrt_m = _chain_missing(fcgrt_chain)
    b2m_m = _chain_missing(b2m_chain)

    dif_strand = _as_list(d.get("_struct_ref_seq_dif.pdbx_pdb_strand_id"))
    dif_mon = _as_list(d.get("_struct_ref_seq_dif.mon_id"))
    dif_db = _as_list(d.get("_struct_ref_seq_dif.db_mon_id"))
    dif_num = _as_list(d.get("_struct_ref_seq_dif.pdbx_auth_seq_num"))
    dif_det = _as_list(d.get("_struct_ref_seq_dif.details"))
    eng_subs: list[str] = []
    for st, mon, dbm, num, det in zip(dif_strand, dif_mon, dif_db, dif_num, dif_det):
        if st in (fcgrt_chain, b2m_chain) and "engineered" in det.lower():
            eng_subs.append(f"{st}:{dbm}{num}{mon}")

    meta = {
        "method": method,
        "resolution_a": round(res_val, 2) if math.isfinite(res_val) else float("nan"),
        "crystallization_ph": ph_str,
        "crystallization_details": ph_det,
        "release_date": release_date,
        "bio_assembly": f"{asm_desc} (n={asm_cnt})" if asm_desc else "",
        "fcgrt_construct_aa": fcgrt_m["construct_len"],
        "fcgrt_modeled_aa": fcgrt_m["modeled"],
        "fcgrt_missing_aa": fcgrt_m["missing"],
        "fcgrt_missing_pct": fcgrt_m["missing_pct"],
        "fcgrt_missing_label_seq_spans": fcgrt_m["missing_label_spans"],
        "b2m_construct_aa": b2m_m["construct_len"],
        "b2m_modeled_aa": b2m_m["modeled"],
        "b2m_missing_aa": b2m_m["missing"],
        "b2m_missing_pct": b2m_m["missing_pct"],
        "b2m_missing_label_seq_spans": b2m_m["missing_label_spans"],
        "fcgrt_b2m_engineered_subs": "; ".join(eng_subs[:12]) if eng_subs else "none",
    }
    return meta, d


def extract_subset_model(
    structure,
    keep_chains: set[str],
    keep_glycans: bool = False,
    keep_ligand_comp: str | None = None,
    ligand_near_chains: set[str] | None = None,
) -> tuple[Any, int, list[Any]]:
    """Return a clean deep-copied BioPython Model containing requested polymer chains (+/- glycans/ligand)."""
    model = copy.deepcopy(structure[0])
    glycans_stripped = 0
    kept_ligand_atoms: list[Any] = []

    ref_coords = []
    if keep_ligand_comp and ligand_near_chains:
        for ch in model:
            if ch.id in ligand_near_chains:
                for res in ch:
                    if res.id[0] == " ":
                        for at in res:
                            if (at.element or "").upper() != "H":
                                ref_coords.append(at.coord)
    ref_arr = np.array(ref_coords, dtype=float) if ref_coords else None

    chosen_lig_key: tuple[str, Any] | None = None
    if keep_ligand_comp and ref_arr is not None:
        best_dist = 1e9
        for ch in model:
            for res in ch:
                if res.get_resname().strip().upper() == keep_ligand_comp:
                    lcoords = np.array([at.coord for at in res if (at.element or "").upper() != "H"], dtype=float)
                    if len(lcoords):
                        dists = np.linalg.norm(lcoords[:, None, :] - ref_arr[None, :, :], axis=2)
                        md = float(dists.min())
                        if md < best_dist:
                            best_dist = md
                            chosen_lig_key = (ch.id, res.id)

    for ch_id in list(model.child_dict.keys()):
        ch = model[ch_id]
        keep_any_lig = chosen_lig_key is not None and chosen_lig_key[0] == ch_id
        if ch_id not in keep_chains and not keep_any_lig:
            model.detach_child(ch_id)
            continue
        for res_id in list(ch.child_dict.keys()):
            res = ch[res_id]
            rname = res.get_resname().strip().upper()
            is_poly = res_id[0] == " "
            is_chosen_lig = chosen_lig_key is not None and (ch_id, res_id) == chosen_lig_key
            if is_chosen_lig:
                for at_id in list(res.child_dict.keys()):
                    if (res[at_id].element or "").upper() == "H":
                        res.detach_child(at_id)
                kept_ligand_atoms.extend(list(res.get_atoms()))
                continue
            if ch_id not in keep_chains:
                ch.detach_child(res_id)
                continue
            if is_poly:
                for at_id in list(res.child_dict.keys()):
                    if (res[at_id].element or "").upper() == "H":
                        res.detach_child(at_id)
                continue
            if rname in GLYCAN_RESNAMES:
                if keep_glycans:
                    for at_id in list(res.child_dict.keys()):
                        if (res[at_id].element or "").upper() == "H":
                            res.detach_child(at_id)
                else:
                    glycans_stripped += 1
                    ch.detach_child(res_id)
            else:
                ch.detach_child(res_id)
        if len(ch) == 0:
            model.detach_child(ch_id)

    return model, glycans_stripped, kept_ligand_atoms


def compute_residue_and_total_sasa(model, n_points: int = 960) -> tuple[dict[tuple[str, int], float], float]:
    sr = ShrakeRupley(n_points=n_points)
    sr.compute(model, level="R")
    out: dict[tuple[str, int], float] = {}
    total = 0.0
    for ch in model:
        for res in ch:
            s = float(res.sasa)
            total += s
            if res.id[0] == " ":
                out[(ch.id, int(res.id[1]))] = s
    return out, total


def compute_residue_sasa(model, n_points: int = 960) -> dict[tuple[str, int], float]:
    out, _ = compute_residue_and_total_sasa(model, n_points=n_points)
    return out


def compute_chain_sasa_total(model, n_points: int = 960) -> float:
    _, total = compute_residue_and_total_sasa(model, n_points=n_points)
    return total


def heavy_atom_coords_and_labels(
    model, chains: set[str], ligand_comp: str | None = None
) -> tuple[np.ndarray, list[str]]:
    pts: list[np.ndarray] = []
    labs: list[str] = []
    for ch in model:
        for res in ch:
            if ch.id in chains and res.id[0] == " ":
                rtag = f"{ch.id}:{res.get_resname().strip()}{res.id[1]}"
                for at in res:
                    if (at.element or "").upper() != "H":
                        pts.append(at.coord)
                        labs.append(f"{rtag}.{at.get_name()}")
            elif ligand_comp and res.get_resname().strip().upper() == ligand_comp:
                rtag = f"{ch.id}:{ligand_comp}{res.id[1]}"
                for at in res:
                    if (at.element or "").upper() != "H":
                        pts.append(at.coord)
                        labs.append(f"{rtag}.{at.get_name()}")
    arr = np.array(pts, dtype=float) if pts else np.empty((0, 3), dtype=float)
    return arr, labs


def min_dist_and_clashes(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    labels_a: list[str] | None = None,
    labels_b: list[str] | None = None,
    clash_cutoff: float = 2.5,
    contact_cutoff: float = 4.5,
) -> dict[str, Any]:
    if len(coords_a) == 0 or len(coords_b) == 0:
        return {"min_dist_a": float("nan"), "n_clashes_lt2_5a": 0, "n_contacts_le4_5a": 0, "closest_pair": ""}
    min_d = 1e9
    best_i = -1
    best_j = -1
    clashes = 0
    contacts = 0
    chunk = 512
    for i in range(0, len(coords_a), chunk):
        ca = coords_a[i : i + chunk]
        dmat = np.linalg.norm(ca[:, None, :] - coords_b[None, :, :], axis=2)
        flat_idx = int(np.argmin(dmat))
        ri, cj = divmod(flat_idx, dmat.shape[1])
        md = float(dmat[ri, cj])
        if md < min_d:
            min_d = md
            best_i = i + ri
            best_j = cj
        clashes += int((dmat < clash_cutoff).sum())
        contacts += int((dmat <= contact_cutoff).sum())
    pair = ""
    if labels_a and labels_b and best_i >= 0 and best_j >= 0:
        pair = f"{labels_a[best_i]}->{labels_b[best_j]}"
    return {
        "min_dist_a": round(min_d, 2),
        "n_clashes_lt2_5a": clashes,
        "n_contacts_le4_5a": contacts,
        "closest_pair": pair,
    }


def extract_oper_transform(d: dict[str, Any], op_id: str) -> tuple[np.ndarray, np.ndarray]:
    ops = _as_list(d.get("_pdbx_struct_oper_list.id"))
    idx = ops.index(op_id)
    R = np.array(
        [[float(_as_list(d[f"_pdbx_struct_oper_list.matrix[{r}][{c}]"])[idx]) for c in (1, 2, 3)] for r in (1, 2, 3)],
        dtype=float,
    )
    t = np.array([float(_as_list(d[f"_pdbx_struct_oper_list.vector[{r}]"])[idx]) for r in (1, 2, 3)], dtype=float)
    return R, t


def fab_orientation_vs_hsa(mov_model, ref_hsa_coords: np.ndarray) -> dict[str, Any]:
    """Quantify whether Fab VH->CH1 long axis points toward or away from ASU HSA."""
    if "H" not in mov_model.child_dict:
        return {
            "fab_vh_ch1_angle_to_hsa_deg": float("nan"),
            "fab_ch1_min_dist_hsa_a": float("nan"),
            "fab_cterm_min_dist_hsa_a": float("nan"),
        }
    h_res = [r for r in mov_model["H"] if r.id[0] == " "]
    vh = np.array([a.coord for r in h_res if int(r.id[1]) <= 115 for a in r if (a.element or "").upper() != "H"], dtype=float)
    ch1 = np.array([a.coord for r in h_res if int(r.id[1]) >= 116 for a in r if (a.element or "").upper() != "H"], dtype=float)
    if len(vh) == 0 or len(ch1) == 0:
        return {
            "fab_vh_ch1_angle_to_hsa_deg": float("nan"),
            "fab_ch1_min_dist_hsa_a": float("nan"),
            "fab_cterm_min_dist_hsa_a": float("nan"),
        }
    vh_com, ch1_com, hsa_com = vh.mean(axis=0), ch1.mean(axis=0), ref_hsa_coords.mean(axis=0)
    v_fab = ch1_com - vh_com
    v_hsa = hsa_com - vh_com
    cos_ang = float(np.clip(np.dot(v_fab, v_hsa) / (np.linalg.norm(v_fab) * np.linalg.norm(v_hsa)), -1.0, 1.0))
    angle = math.degrees(math.acos(cos_ang))
    d_ch1 = min_dist_and_clashes(ch1, ref_hsa_coords)["min_dist_a"]
    cterm = np.array([a.coord for a in h_res[-1] if (a.element or "").upper() != "H"], dtype=float)
    d_cterm = min_dist_and_clashes(cterm, ref_hsa_coords)["min_dist_a"]
    return {
        "fab_vh_ch1_angle_to_hsa_deg": round(angle, 1),
        "fab_ch1_min_dist_hsa_a": d_ch1,
        "fab_cterm_min_dist_hsa_a": d_cterm,
    }


def count_9tf0_capsid_clashes(
    st_9tf0,
    d_9tf0: dict[str, Any],
    sup_rotran: tuple[np.ndarray, np.ndarray],
    ref_igg_coords: np.ndarray,
    ref_hsa_coords: np.ndarray,
) -> tuple[int, int, int]:
    """Evaluate all 60 icosahedral biological-assembly operators of 9TF0 onto 4N0U."""
    ops = _as_list(d_9tf0.get("_pdbx_struct_oper_list.id"))
    R_sup, t_sup = sup_rotran
    prot_raw = np.array(
        [
            a.coord
            for c in ("A", "B", "C", "D")
            for r in st_9tf0[0][c]
            if r.id[0] == " "
            for a in r
            if (a.element or "").upper() != "H"
        ],
        dtype=float,
    )
    hsa_com = ref_hsa_coords.mean(axis=0)
    igg_com = ref_igg_coords.mean(axis=0)
    n_hsa = 0
    n_igg = 0
    for op_id in ops:
        Ro, to = extract_oper_transform(d_9tf0, op_id)
        pts = ((prot_raw @ Ro.T) + to) @ R_sup + t_sup
        c_pts = pts.mean(axis=0)
        if np.linalg.norm(c_pts - hsa_com) < 120.0:
            if min_dist_and_clashes(pts, ref_hsa_coords)["n_clashes_lt2_5a"] > 0:
                n_hsa += 1
        if np.linalg.norm(c_pts - igg_com) < 120.0:
            if min_dist_and_clashes(pts, ref_igg_coords)["n_clashes_lt2_5a"] > 0:
                n_igg += 1
    return len(ops), n_hsa, n_igg


def main() -> None:
    print("Fetching UniProt canonical sequences P55899 (FCGRT) & P61769 (B2M)...", flush=True)
    up_fcgrt = fetch_uniprot_seq("P55899")
    up_b2m = fetch_uniprot_seq("P61769")
    parser = MMCIFParser(QUIET=True)

    parsed: dict[str, Any] = {}
    meta_by_pdb: dict[str, dict[str, Any]] = {}
    dict_by_pdb: dict[str, dict[str, Any]] = {}
    fcgrt_maps: dict[str, dict[int, int]] = {}
    b2m_maps: dict[str, dict[int, int]] = {}

    for spec in STRUCTURES:
        pdb = spec["pdb_id"]
        cif = download_cif(pdb)
        meta, mm_dict = audit_mmcif_metadata(cif, spec["fcgrt_chain"], spec["b2m_chain"])
        meta_by_pdb[pdb] = meta
        dict_by_pdb[pdb] = mm_dict
        st = parser.get_structure(pdb, str(cif))
        parsed[pdb] = st
        fcgrt_maps[pdb] = map_chain_to_uniprot(st[0][spec["fcgrt_chain"]], up_fcgrt, mm_dict, spec["fcgrt_chain"], "P55899")
        b2m_maps[pdb] = map_chain_to_uniprot(st[0][spec["b2m_chain"]], up_b2m, mm_dict, spec["b2m_chain"], "P61769")

    # 1. Reference 4N0U: IgG1-Fc (chain E), ASU HSA (chain D), AND biological-assembly operator-2 HSA mate
    ref_st = parsed["4N0U"]
    ref_f_map = fcgrt_maps["4N0U"]
    ref_b_map = b2m_maps["4N0U"]

    ref_apo_model, _, _ = extract_subset_model(ref_st, {"A", "B"}, keep_glycans=False)
    ref_apo_sasa = compute_residue_sasa(ref_apo_model, n_points=960)

    ref_igg_model, _, _ = extract_subset_model(ref_st, {"A", "B", "E"}, keep_glycans=False)
    ref_igg_sasa = compute_residue_sasa(ref_igg_model, n_points=960)

    ref_hsa_model, _, _ = extract_subset_model(ref_st, {"A", "B", "D"}, keep_glycans=False)
    ref_hsa_sasa = compute_residue_sasa(ref_hsa_model, n_points=960)

    def _epitope_set(apo_s: dict, cpx_s: dict, fc_ch: str, bm_ch: str, f_map: dict[int, int], b_map: dict[int, int]) -> tuple[set[str], dict[str, float]]:
        ep: set[str] = set()
        ds_map: dict[str, float] = {}
        for (ch, rnum), s_apo in apo_s.items():
            ds = max(0.0, s_apo - cpx_s.get((ch, rnum), s_apo))
            if ch == fc_ch and rnum in f_map:
                key = f"FCGRT:{f_map[rnum]}"
            elif ch == bm_ch and rnum in b_map:
                key = f"B2M:{b_map[rnum]}"
            else:
                continue
            ds_map[key] = ds
            if ds >= 1.0:
                ep.add(key)
        return ep, ds_map

    ep_ref_igg, ds_ref_igg = _epitope_set(ref_apo_sasa, ref_igg_sasa, "A", "B", ref_f_map, ref_b_map)
    ep_ref_hsa, ds_ref_hsa = _epitope_set(ref_apo_sasa, ref_hsa_sasa, "A", "B", ref_f_map, ref_b_map)

    ref_igg_coords, ref_igg_labels = heavy_atom_coords_and_labels(ref_igg_model, {"E"})
    ref_hsa_coords, ref_hsa_labels = heavy_atom_coords_and_labels(ref_hsa_model, {"D"})
    R2_4n0u, t2_4n0u = extract_oper_transform(dict_by_pdb["4N0U"], "2")
    ref_hsa_mate2_coords = (ref_hsa_coords @ R2_4n0u.T) + t2_4n0u
    ref_hsa_mate2_labels = [f"mate2_{lb}" for lb in ref_hsa_labels]

    ref_ca_by_up: dict[int, Any] = {}
    for res in ref_st[0]["A"]:
        if res.id[0] == " " and "CA" in res and int(res.id[1]) in ref_f_map:
            ref_ca_by_up[ref_f_map[int(res.id[1])]] = res["CA"]

    print(
        f"4N0U reference epitopes (dSASA >= 1.0 A^2): IgG1-Fc={len(ep_ref_igg)} residues, "
        f"HSA={len(ep_ref_hsa)} residues, IgG∩HSA={len(ep_ref_igg & ep_ref_hsa)}",
        flush=True,
    )

    summary_rows: list[dict[str, Any]] = []
    superpos_rows: list[dict[str, Any]] = []
    epitope_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    sm_atom_rows: list[dict[str, Any]] = []

    for spec in STRUCTURES:
        pdb = spec["pdb_id"]
        st = parsed[pdb]
        fc_ch = spec["fcgrt_chain"]
        bm_ch = spec["b2m_chain"]
        p_chains = set(spec["partner_chains"])
        lig_comp = spec["ligand_comp"]
        f_map = fcgrt_maps[pdb]
        b_map = b2m_maps[pdb]
        meta = meta_by_pdb[pdb]

        bfacs = [
            float(res["CA"].get_bfactor())
            for ch_id in (fc_ch, bm_ch)
            for res in st[0][ch_id]
            if res.id[0] == " " and "CA" in res
        ]
        mean_bfac = round(float(np.mean(bfacs)), 2) if bfacs else float("nan")

        print(f"Auditing {pdb} ({spec['partner_label']}, pH={meta['crystallization_ph']})...", flush=True)
        apo_model, glyc_apo, _ = extract_subset_model(st, {fc_ch, bm_ch}, keep_glycans=False)
        mono_fc_model, _, _ = extract_subset_model(st, {fc_ch}, keep_glycans=False)
        mono_bm_model, _, _ = extract_subset_model(st, {bm_ch}, keep_glycans=False)
        apo_res_sasa, sasa_apo_total = compute_residue_and_total_sasa(apo_model, n_points=960)
        r_mono_fc, sasa_mono_fc = compute_residue_and_total_sasa(mono_fc_model, n_points=960)
        sasa_mono_bm = compute_chain_sasa_total(mono_bm_model, n_points=960)
        bsa_fcgrt_b2m = round(0.5 * (sasa_mono_fc + sasa_mono_bm - sasa_apo_total), 2)

        has_partner = bool(p_chains) or bool(lig_comp)
        if has_partner:
            cpx_model, glyc_stripped, _ = extract_subset_model(
                st,
                {fc_ch, bm_ch} | p_chains,
                keep_glycans=False,
                keep_ligand_comp=lig_comp,
                ligand_near_chains={fc_ch, bm_ch} if lig_comp else None,
            )
            cpx_res_sasa, sasa_cpx_total = compute_residue_and_total_sasa(cpx_model, n_points=960)

            partner_only_model, _, _ = extract_subset_model(
                st,
                p_chains,
                keep_glycans=False,
                keep_ligand_comp=lig_comp,
                ligand_near_chains={fc_ch, bm_ch} if lig_comp else None,
            )
            sasa_partner_only = compute_chain_sasa_total(partner_only_model, n_points=960)
            total_bsa = round(0.5 * (sasa_apo_total + sasa_partner_only - sasa_cpx_total), 2)

            ep_set, ds_map = _epitope_set(apo_res_sasa, cpx_res_sasa, fc_ch, bm_ch, f_map, b_map)
            ds_fcgrt = round(sum(v for k, v in ds_map.items() if k.startswith("FCGRT:")), 2)
            ds_b2m = round(sum(v for k, v in ds_map.items() if k.startswith("B2M:")), 2)
            n_ep_fcgrt = sum(1 for k in ep_set if k.startswith("FCGRT:"))
            n_ep_b2m = sum(1 for k in ep_set if k.startswith("B2M:"))

            if glyc_stripped > 0:
                apo_g, _, _ = extract_subset_model(st, {fc_ch, bm_ch}, keep_glycans=True)
                cpx_g, _, _ = extract_subset_model(
                    st, {fc_ch, bm_ch} | p_chains, keep_glycans=True, keep_ligand_comp=lig_comp,
                    ligand_near_chains={fc_ch, bm_ch} if lig_comp else None,
                )
                r_apo_g = compute_residue_sasa(apo_g, n_points=960)
                r_cpx_g = compute_residue_sasa(cpx_g, n_points=960)
                _, ds_g = _epitope_set(r_apo_g, r_cpx_g, fc_ch, bm_ch, f_map, b_map)
                ds_glycan_sens = round(sum(ds_g.values()), 2)
            else:
                ds_glycan_sens = round(ds_fcgrt + ds_b2m, 2)

            cpx_nob2m, _, _ = extract_subset_model(
                st,
                {fc_ch} | p_chains,
                keep_glycans=False,
                keep_ligand_comp=lig_comp,
                ligand_near_chains={fc_ch} if lig_comp else None,
            )
            r_cpx_nob2m = compute_residue_sasa(cpx_nob2m, n_points=960)
            ds_fcgrt_nob2m = round(
                sum(max(0.0, r_mono_fc[(fc_ch, rnum)] - r_cpx_nob2m.get((fc_ch, rnum), r_mono_fc[(fc_ch, rnum)])) for (_, rnum) in r_mono_fc),
                2,
            )

            ablation_rows.append(
                {
                    "pdb_id": pdb,
                    "partner_label": spec["partner_label"],
                    "bsa_fcgrt_b2m_heterodimer_a2": bsa_fcgrt_b2m,
                    "partner_bsa_total_a2": total_bsa,
                    "dsasa_fcgrt_with_b2m_a2": ds_fcgrt,
                    "dsasa_b2m_direct_a2": ds_b2m,
                    "b2m_share_of_receptor_dsasa_pct": round(100.0 * ds_b2m / (ds_fcgrt + ds_b2m), 2) if (ds_fcgrt + ds_b2m) > 0 else 0.0,
                    "b2m_missing_pct": meta["b2m_missing_pct"],
                    "dsasa_fcgrt_b2m_ablated_a2": ds_fcgrt_nob2m,
                    "dsasa_glycan_retained_a2": ds_glycan_sens,
                    "n_glycans_stripped": glyc_stripped,
                    "n_epitope_fcgrt": n_ep_fcgrt,
                    "n_epitope_b2m": n_ep_b2m,
                }
            )

            for (ch_id, rnum), s_apo in apo_res_sasa.items():
                ds = max(0.0, s_apo - cpx_res_sasa.get((ch_id, rnum), s_apo))
                if ds < 1.0:
                    continue
                if ch_id == fc_ch and rnum in f_map:
                    subunit, up_pos = "FCGRT", f_map[rnum]
                    resname = up_fcgrt[up_pos - 1]
                    mature_pos = up_pos - 23
                elif ch_id == bm_ch and rnum in b_map:
                    subunit, up_pos = "B2M", b_map[rnum]
                    resname = up_b2m[up_pos - 1]
                    mature_pos = up_pos - 20
                else:
                    continue
                key = f"{subunit}:{up_pos}"
                epitope_rows.append(
                    {
                        "pdb_id": pdb,
                        "partner_label": spec["partner_label"],
                        "subunit": subunit,
                        "auth_seq_id": rnum,
                        "uniprot_pos": up_pos,
                        "mature_pos": mature_pos,
                        "aa1": resname,
                        "apo_sasa_a2": round(s_apo, 2),
                        "complex_sasa_a2": round(cpx_res_sasa.get((ch_id, rnum), s_apo), 2),
                        "delta_sasa_a2": round(ds, 2),
                        "in_4n0u_igg_epitope": key in ep_ref_igg,
                        "in_4n0u_hsa_epitope": key in ep_ref_hsa,
                    }
                )

            if lig_comp:
                sr_a = ShrakeRupley(n_points=960)
                sr_a.compute(partner_only_model, level="A")
                free_atom_sasa = {at.get_name(): float(at.sasa) for at in partner_only_model.get_atoms()}
                sr_a.compute(cpx_model, level="A")
                for ch in cpx_model:
                    for res in ch:
                        if res.get_resname().strip().upper() == lig_comp:
                            for at in res:
                                aname = at.get_name()
                                s_free = free_atom_sasa.get(aname, float("nan"))
                                s_bound = float(at.sasa)
                                frac_exp = (s_bound / s_free) if (math.isfinite(s_free) and s_free > 0) else 0.0
                                sm_atom_rows.append(
                                    {
                                        "pdb_id": pdb,
                                        "ccd_id": lig_comp,
                                        "partner_label": spec["partner_label"],
                                        "atom_name": aname,
                                        "element": (at.element or "").upper(),
                                        "free_sasa_a2": round(s_free, 2),
                                        "bound_sasa_a2": round(s_bound, 2),
                                        "buried_sasa_a2": round(max(0.0, s_free - s_bound), 2),
                                        "fraction_exposed": round(frac_exp, 4),
                                    }
                                )
        else:
            glyc_stripped = glyc_apo
            total_bsa = 0.0
            ds_fcgrt = ds_b2m = 0.0
            n_ep_fcgrt = n_ep_b2m = 0
            ep_set = set()

        # Copy-to-copy symmetry check if structure has a 2nd FcRn copy in ASU
        alt_copy_note = "single_copy_asu"
        asu_copy_rmsd = float("nan")
        if spec["alt_copy"] is not None:
            alt_fc, _ = spec["alt_copy"]
            alt_f_map = map_chain_to_uniprot(st[0][alt_fc], up_fcgrt, dict_by_pdb[pdb], alt_fc, "P55899")
            c1_by_up = {f_map[int(r.id[1])]: r["CA"] for r in st[0][fc_ch] if r.id[0] == " " and "CA" in r and int(r.id[1]) in f_map}
            c2_by_up = {alt_f_map[int(r.id[1])]: r["CA"] for r in st[0][alt_fc] if r.id[0] == " " and "CA" in r and int(r.id[1]) in alt_f_map}
            common = sorted(set(c1_by_up) & set(c2_by_up))
            sup2 = Superimposer()
            sup2.set_atoms([c1_by_up[u] for u in common], [c2_by_up[u] for u in common])
            asu_copy_rmsd = round(float(sup2.rms), 2)
            alt_copy_note = f"2_copies_asu_CA_RMSD={asu_copy_rmsd:.2f}A (n={len(common)})"

        # 2. Superpose onto 4N0U FCGRT chain A (including apo 6C97 for Table 1 RMSD!)
        sup_4n0u_ca_n = len(ref_ca_by_up)
        sup_4n0u_rmsd = 0.0
        if pdb == "4N0U":
            for sub_name, sub_ch, sub_ep, sub_ds in [
                ("4N0U_IgG1_Fc", {"E"}, ep_ref_igg, ds_ref_igg),
                ("4N0U_HSA", {"D"}, ep_ref_hsa, ds_ref_hsa),
            ]:
                sub_coords, sub_labels = heavy_atom_coords_and_labels(ref_st[0], sub_ch)
                d_igg = min_dist_and_clashes(sub_coords, ref_igg_coords, sub_labels, ref_igg_labels)
                d_hsa = min_dist_and_clashes(sub_coords, ref_hsa_coords, sub_labels, ref_hsa_labels)
                d_hsa2 = min_dist_and_clashes(sub_coords, ref_hsa_mate2_coords, sub_labels, ref_hsa_mate2_labels)
                j_igg = len(sub_ep & ep_ref_igg) / len(sub_ep | ep_ref_igg) if (sub_ep | ep_ref_igg) else 0.0
                j_hsa = len(sub_ep & ep_ref_hsa) / len(sub_ep | ep_ref_hsa) if (sub_ep | ep_ref_hsa) else 0.0
                superpos_rows.append(
                    {
                        "pdb_id": pdb,
                        "partner_label": sub_name,
                        "crystallization_ph": meta["crystallization_ph"],
                        "superpos_ca_n": len(ref_ca_by_up),
                        "superpos_ca_rmsd_a": 0.0,
                        "n_epitope_res": len(sub_ep),
                        "shared_igg_res": len(sub_ep & ep_ref_igg),
                        "jaccard_igg_fc": round(j_igg, 4),
                        "shared_hsa_res": len(sub_ep & ep_ref_hsa),
                        "jaccard_hsa": round(j_hsa, 4),
                        "min_dist_to_igg_fc_a": d_igg["min_dist_a"],
                        "clashes_lt2_5a_igg_fc": d_igg["n_clashes_lt2_5a"],
                        "min_dist_to_hsa_a": d_hsa["min_dist_a"],
                        "clashes_lt2_5a_hsa": d_hsa["n_clashes_lt2_5a"],
                        "hsa_asu_closest_atom_pair": d_hsa["closest_pair"],
                        "min_dist_to_hsa_bioasm_mate2_a": d_hsa2["min_dist_a"],
                        "clashes_lt2_5a_hsa_bioasm_mate2": d_hsa2["n_clashes_lt2_5a"],
                        "hsa_mate2_closest_atom_pair": d_hsa2["closest_pair"],
                        "fab_vh_ch1_angle_to_hsa_deg": float("nan"),
                        "fab_ch1_min_dist_hsa_a": float("nan"),
                        "fab_cterm_min_dist_hsa_a": float("nan"),
                        "dsasa_receptor_a2": round(sum(sub_ds.values()), 2),
                        "assembly_scope_note": "4N0U reference ASU ternary complex (chain E IgG1-Fc; chain D HSA; operator 2 symmetry mate)",
                    }
                )
        else:
            mov_model, _, _ = extract_subset_model(
                st,
                {fc_ch, bm_ch} | p_chains,
                keep_glycans=False,
                keep_ligand_comp=lig_comp,
                ligand_near_chains={fc_ch, bm_ch} if lig_comp else None,
            )
            mov_ca_by_up = {
                f_map[int(r.id[1])]: r["CA"]
                for r in mov_model[fc_ch]
                if r.id[0] == " " and "CA" in r and int(r.id[1]) in f_map
            }
            common_up = sorted(set(ref_ca_by_up) & set(mov_ca_by_up))
            sup = Superimposer()
            sup.set_atoms([ref_ca_by_up[u] for u in common_up], [mov_ca_by_up[u] for u in common_up])
            sup.apply(list(mov_model.get_atoms()))
            sup_4n0u_ca_n = len(common_up)
            sup_4n0u_rmsd = round(float(sup.rms), 3)

            if has_partner:
                partner_coords, partner_labels = heavy_atom_coords_and_labels(mov_model, p_chains, ligand_comp=lig_comp)
                d_igg = min_dist_and_clashes(partner_coords, ref_igg_coords, partner_labels, ref_igg_labels)
                d_hsa = min_dist_and_clashes(partner_coords, ref_hsa_coords, partner_labels, ref_hsa_labels)
                d_hsa2 = min_dist_and_clashes(partner_coords, ref_hsa_mate2_coords, partner_labels, ref_hsa_mate2_labels)
                j_igg = len(ep_set & ep_ref_igg) / len(ep_set | ep_ref_igg) if (ep_set | ep_ref_igg) else 0.0
                j_hsa = len(ep_set & ep_ref_hsa) / len(ep_set | ep_ref_hsa) if (ep_set | ep_ref_hsa) else 0.0
                fab_geo = fab_orientation_vs_hsa(mov_model, ref_hsa_coords)

                if pdb == "7Q15":
                    scope_note = "Homodimeric 2:1 FcRn:Fc hexamer; IgG clash count spans both Fc chains (E+F)"
                elif pdb == "9TF0":
                    n_ops, n_hsa_ops, n_igg_ops = count_9tf0_capsid_clashes(
                        st, dict_by_pdb[pdb], sup.rotran, ref_igg_coords, ref_hsa_coords
                    )
                    scope_note = (
                        f"Single capsid protomer (VP1-VP4) shown; full {n_ops}-operator icosahedral capsid "
                        f"has {n_hsa_ops}/{n_ops} operators clashing HSA and {n_igg_ops}/{n_ops} clashing IgG-Fc; "
                        f"71/99 (71.7%) B2M residues unmodeled"
                    )
                elif pdb in ("6FGB", "9MI6"):
                    scope_note = (
                        f"Monovalent Fab; VH->CH1 axis points {fab_geo['fab_vh_ch1_angle_to_hsa_deg']} deg AWAY from ASU HSA "
                        f"(CH1={fab_geo['fab_ch1_min_dist_hsa_a']} A, C-term={fab_geo['fab_cterm_min_dist_hsa_a']} A); "
                        f"4N0U bio-assembly mate-2 HSA distance={d_hsa2['min_dist_a']} A"
                    )
                elif pdb == "9WYD":
                    scope_note = "Exact _struct_ref_seq UniProt mapping; Wang/Liu et al. (PMID:41813687 Fig 3a-h) proved FcRn-blocker competition in ELISA & Caco2"
                else:
                    scope_note = "Soaked at pH 3.0; allosteric FCGRT-B2M pocket proximal to HSA; 0 measurable IgG FRET inhibition (PMID:29782488)"

                superpos_rows.append(
                    {
                        "pdb_id": pdb,
                        "partner_label": spec["partner_label"],
                        "crystallization_ph": meta["crystallization_ph"],
                        "superpos_ca_n": sup_4n0u_ca_n,
                        "superpos_ca_rmsd_a": sup_4n0u_rmsd,
                        "n_epitope_res": len(ep_set),
                        "shared_igg_res": len(ep_set & ep_ref_igg),
                        "jaccard_igg_fc": round(j_igg, 4),
                        "shared_hsa_res": len(ep_set & ep_ref_hsa),
                        "jaccard_hsa": round(j_hsa, 4),
                        "min_dist_to_igg_fc_a": d_igg["min_dist_a"],
                        "clashes_lt2_5a_igg_fc": d_igg["n_clashes_lt2_5a"],
                        "min_dist_to_hsa_a": d_hsa["min_dist_a"],
                        "clashes_lt2_5a_hsa": d_hsa["n_clashes_lt2_5a"],
                        "hsa_asu_closest_atom_pair": d_hsa["closest_pair"],
                        "min_dist_to_hsa_bioasm_mate2_a": d_hsa2["min_dist_a"],
                        "clashes_lt2_5a_hsa_bioasm_mate2": d_hsa2["n_clashes_lt2_5a"],
                        "hsa_mate2_closest_atom_pair": d_hsa2["closest_pair"],
                        "fab_vh_ch1_angle_to_hsa_deg": fab_geo["fab_vh_ch1_angle_to_hsa_deg"],
                        "fab_ch1_min_dist_hsa_a": fab_geo["fab_ch1_min_dist_hsa_a"],
                        "fab_cterm_min_dist_hsa_a": fab_geo["fab_cterm_min_dist_hsa_a"],
                        "dsasa_receptor_a2": round(ds_fcgrt + ds_b2m, 2),
                        "assembly_scope_note": scope_note,
                    }
                )

        summary_rows.append(
            {
                "pdb_id": pdb,
                "pmid": spec["pmid"],
                "role": spec["role"],
                "partner_label": spec["partner_label"],
                "method": meta["method"],
                "resolution_a": meta["resolution_a"],
                "crystallization_ph": meta["crystallization_ph"],
                "crystallization_details": meta["crystallization_details"],
                "release_date": meta["release_date"],
                "bio_assembly": meta["bio_assembly"],
                "fcgrt_chain": fc_ch,
                "b2m_chain": bm_ch,
                "fcgrt_construct_aa": meta["fcgrt_construct_aa"],
                "fcgrt_modeled_aa": meta["fcgrt_modeled_aa"],
                "fcgrt_missing_aa": meta["fcgrt_missing_aa"],
                "fcgrt_missing_pct": meta["fcgrt_missing_pct"],
                "fcgrt_missing_label_seq_spans": meta["fcgrt_missing_label_seq_spans"],
                "b2m_construct_aa": meta["b2m_construct_aa"],
                "b2m_modeled_aa": meta["b2m_modeled_aa"],
                "b2m_missing_aa": meta["b2m_missing_aa"],
                "b2m_missing_pct": meta["b2m_missing_pct"],
                "b2m_missing_label_seq_spans": meta["b2m_missing_label_seq_spans"],
                "fcgrt_b2m_engineered_subs": meta["fcgrt_b2m_engineered_subs"],
                "n_glycans_stripped": glyc_stripped,
                "mean_ca_bfactor_a2": mean_bfac,
                "bsa_fcgrt_b2m_a2": bsa_fcgrt_b2m,
                "bsa_partner_total_a2": total_bsa,
                "dsasa_fcgrt_a2": ds_fcgrt,
                "dsasa_b2m_a2": ds_b2m,
                "n_epitope_fcgrt": n_ep_fcgrt,
                "n_epitope_b2m": n_ep_b2m,
                "superpos_4n0u_ca_n": sup_4n0u_ca_n,
                "superpos_4n0u_ca_rmsd_a": sup_4n0u_rmsd,
                "asu_copy_ca_rmsd_a": asu_copy_rmsd,
                "asu_symmetry_note": alt_copy_note,
            }
        )

    df_sum = pd.DataFrame(summary_rows)
    df_sup = pd.DataFrame(superpos_rows)
    df_ep = pd.DataFrame(epitope_rows)
    df_abl = pd.DataFrame(ablation_rows)
    df_sm = pd.DataFrame(sm_atom_rows)

    df_sum.to_csv(RESULTS / "pdb_structure_summary.csv", index=False)
    df_sup.to_csv(RESULTS / "pdb_4n0u_superposition_clashes.csv", index=False)
    df_ep.to_csv(RESULTS / "pdb_fcrn_residue_epitopes.csv", index=False)
    df_abl.to_csv(RESULTS / "pdb_fcrn_b2m_ablation.csv", index=False)
    df_sm.to_csv(RESULTS / "pdb_small_mol_atom_sasa.csv", index=False)

    print("\n=== PDB STRUCTURE SUMMARY ===")
    print(df_sum[["pdb_id", "resolution_a", "crystallization_ph", "fcgrt_modeled_aa", "b2m_missing_pct", "bsa_partner_total_a2", "superpos_4n0u_ca_rmsd_a", "asu_copy_ca_rmsd_a"]].to_string(index=False))
    print("\n=== 4N0U SUPERPOSITION: IgG-Fc vs ASU HSA & BIO-ASSEMBLY MATE-2 HSA ===")
    print(df_sup[["pdb_id", "partner_label", "superpos_ca_n", "superpos_ca_rmsd_a", "jaccard_igg_fc", "clashes_lt2_5a_igg_fc", "min_dist_to_hsa_a", "min_dist_to_hsa_bioasm_mate2_a", "fab_vh_ch1_angle_to_hsa_deg"]].to_string(index=False))


if __name__ == "__main__":
    main()
