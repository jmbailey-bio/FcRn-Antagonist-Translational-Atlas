#!/usr/bin/env python3
"""Offline unit and empirical regression test suite for the FcRn Antagonist
Translational Atlas (no live network access required)."""

from __future__ import annotations

import importlib.util
import json
import math
import py_compile
import re
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning, message=r"builtin type [Ss]wig.*")

import pandas as pd
import pymupdf
import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MD_PATH = ROOT / "FcRn_Antagonist_Translational_Atlas_Preprint.md"
PDF_PATH = ROOT / "FcRn_Antagonist_Translational_Atlas_Preprint.pdf"


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


faers_mod = _load_module("faers_core_test", "scripts/02_openfda_faers_ddi_and_labels.py")
compose_mod = _load_module("compose_test", "scripts/06_compose_preprint.py")


class _MockResponse:
    def __init__(self, status_code: int, payload: Any, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text or json.dumps(payload)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _MockSession:
    def __init__(self, responses: list[_MockResponse]):
        self._responses = list(responses)
        self.calls = 0

    def get(self, url, params=None, headers=None, timeout=30):
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


# ---------------------------------------------------------------------------
# 1. OpenFDA Error-Handling & Exact Conditional Zero-Cell Statistics
# ---------------------------------------------------------------------------

def test_openfda_not_found_returns_zero():
    sess = _MockSession([_MockResponse(404, {"error": {"code": "NOT_FOUND", "message": "No matches found!"}})])
    assert faers_mod.fetch_openfda_count("test_expr", session=sess) == 0


def test_openfda_endpoint_not_found_raises():
    sess = _MockSession([_MockResponse(404, {"error": {"code": "ENDPOINT_NOT_FOUND", "message": "Invalid endpoint"}})])
    with pytest.raises(RuntimeError, match="ENDPOINT_NOT_FOUND"):
        faers_mod.fetch_openfda_count("test_expr", session=sess)


def test_openfda_rate_limit_exhausted_raises():
    sess = _MockSession([_MockResponse(429, {"error": {"code": "OVER_RATE_LIMIT", "message": "Rate limit"}})])
    with pytest.raises(RuntimeError, match="429"):
        faers_mod.fetch_openfda_json("https://api.fda.gov/drug/event.json", session=sess, max_retries=1)


def test_openfda_missing_meta_total_raises():
    sess = _MockSession([_MockResponse(200, {"results": []})])
    with pytest.raises(RuntimeError, match="Malformed OpenFDA"):
        faers_mod.fetch_openfda_count("test_expr", session=sess)


def test_openfda_valid_total_returned():
    sess = _MockSession([_MockResponse(200, {"meta": {"results": {"total": 42}}, "results": []})])
    assert faers_mod.fetch_openfda_count("test_expr", session=sess) == 42


def test_zero_cell_fisher_uses_exact_conditional_not_ha_inflation():
    res = faers_mod.safe_fisher_2x2(10, 796, 0, 827)
    assert res["or_method"] == "exact_conditional_mle_zero_cell"
    assert math.isinf(res["or_reported"])
    assert res["ci95_low"] > 2.0
    assert res["fisher_p"] < 0.001


def test_zero_in_exposed_arm_returns_exact_zero_or():
    res = faers_mod.safe_fisher_2x2(0, 145, 2, 479)
    assert res["or_method"] == "exact_conditional_mle_zero_cell"
    assert res["or_reported"] == 0.0
    assert res["ci95_low"] == 0.0
    assert res["ci95_high"] > 0.0


def test_nonzero_fisher_woolf_ci_consistent():
    res = faers_mod.safe_fisher_2x2(124, 682, 33, 794)
    assert res["or_method"] == "exact_unadjusted_woolf_ci"
    assert 4.0 < res["or_reported"] < 4.8
    assert res["ci95_low"] < res["or_reported"] < res["ci95_high"]
    assert res["fisher_p"] < 1e-12


def test_drop_overlap_guarantees_disjoint_sets():
    a = [{"safetyreportid": "1"}, {"safetyreportid": "2"}, {"safetyreportid": "3"}]
    b = [{"safetyreportid": "2"}, {"safetyreportid": "4"}]
    oa, ob, n_sh = faers_mod.drop_overlap(a, b)
    assert n_sh == 1
    assert {r["safetyreportid"] for r in oa}.isdisjoint({r["safetyreportid"] for r in ob})


def test_age_in_years_unit_conversions():
    assert faers_mod.age_in_years({"patient": {"patientonsetage": "65", "patientonsetageunit": "801"}}) == pytest.approx(65.0)
    assert faers_mod.age_in_years({"patient": {"patientonsetage": "6", "patientonsetageunit": "800"}}) == pytest.approx(60.0)
    assert faers_mod.age_in_years({"patient": {"patientonsetage": "24", "patientonsetageunit": "802"}}) == pytest.approx(2.0)
    assert faers_mod.age_in_years({"patient": {"patientonsetage": "-5", "patientonsetageunit": "801"}}) is None


def test_half_up_rounding_no_bankers_drift():
    assert compose_mod.fmt_half_up(2.35, 1) == "2.4"
    assert compose_mod.fmt_half_up(2.45, 1) == "2.5"
    assert compose_mod.fmt_half_up(0.625, 2) == "0.63"
    assert compose_mod.fmt_pct_raw(1, 8, 1) == "12.5%"
    assert compose_mod.fmt_half_up(-0.43, 2) == "−0.43"


# ---------------------------------------------------------------------------
# 2. Structural Biology Empirical Regression Tests (9 PDBs, ASU + Mate-2)
# ---------------------------------------------------------------------------

def test_pdb_summary_contains_all_nine_structures_ph_and_rmsd():
    df = pd.read_csv(RESULTS / "pdb_structure_summary.csv").set_index("pdb_id")
    expected = {"4N0U", "9MI6", "7Q15", "6FGB", "9TF0", "9WYD", "6C97", "6C98", "6C99"}
    assert set(df.index) == expected
    assert df["resolution_a"].notna().all()
    assert df["crystallization_ph"].notna().all()
    assert float(df.loc["9TF0", "resolution_a"]) == pytest.approx(2.26)
    assert float(df.loc["9TF0", "b2m_missing_pct"]) > 70.0
    assert float(df.loc["9MI6", "resolution_a"]) == pytest.approx(2.41)
    assert float(df.loc["7Q15", "asu_copy_ca_rmsd_a"]) == pytest.approx(0.58)
    assert float(df.loc["6C97", "superpos_4n0u_ca_rmsd_a"]) == pytest.approx(0.618, abs=0.01)


def test_4n0u_igg_and_hsa_epitopes_are_disjoint():
    df = pd.read_csv(RESULTS / "pdb_4n0u_superposition_clashes.csv")
    igg = df[(df["pdb_id"] == "4N0U") & (df["partner_label"] == "4N0U_IgG1_Fc")].iloc[0]
    assert igg["jaccard_igg_fc"] == pytest.approx(1.0)
    assert igg["jaccard_hsa"] == pytest.approx(0.0)
    assert igg["clashes_lt2_5a_hsa"] == 0
    assert igg["min_dist_to_hsa_a"] > 20.0


def test_4n0u_asu_and_bioassembly_mate2_hsa_geometry():
    """Verify zero static ASU HSA clashes across all 3 biologics, obtuse Fab VH->CH1
    orientation pointing AWAY from ASU HSA, and symmetry-mate proximity reversal."""
    df = pd.read_csv(RESULTS / "pdb_4n0u_superposition_clashes.csv").set_index("pdb_id")
    for pdb in ("6FGB", "9MI6", "7Q15"):
        assert int(df.loc[pdb, "clashes_lt2_5a_hsa"]) == 0
        assert float(df.loc[pdb, "jaccard_hsa"]) == 0.0
        assert int(df.loc[pdb, "clashes_lt2_5a_igg_fc"]) > 1000
    # ASU chain D distances & Fab VH->CH1 geometry pointing away from ASU HSA
    assert float(df.loc["6FGB", "min_dist_to_hsa_a"]) == pytest.approx(9.70, abs=0.05)
    assert float(df.loc["6FGB", "fab_vh_ch1_angle_to_hsa_deg"]) > 110.0
    assert float(df.loc["6FGB", "fab_ch1_min_dist_hsa_a"]) > 30.0
    assert float(df.loc["9MI6", "min_dist_to_hsa_a"]) == pytest.approx(20.31, abs=0.05)
    assert float(df.loc["9MI6", "fab_vh_ch1_angle_to_hsa_deg"]) > 120.0
    # Biological-assembly operator-2 HSA symmetry mate reverses proximity ranking!
    assert float(df.loc["9MI6", "min_dist_to_hsa_bioasm_mate2_a"]) < 3.5
    assert float(df.loc["6FGB", "min_dist_to_hsa_bioasm_mate2_a"]) > 40.0
    assert float(df.loc["7Q15", "min_dist_to_hsa_bioasm_mate2_a"]) > 19.0


def test_2026_viral_structures_exact_refseq_9wyd_and_9tf0():
    df = pd.read_csv(RESULTS / "pdb_4n0u_superposition_clashes.csv").set_index("pdb_id")
    # Astrovirus 8 (9WYD) exact _struct_ref_seq mapping
    assert float(df.loc["9WYD", "superpos_ca_rmsd_a"]) == pytest.approx(1.362, abs=0.005)
    assert int(df.loc["9WYD", "clashes_lt2_5a_igg_fc"]) == 2047
    assert int(df.loc["9WYD", "clashes_lt2_5a_hsa"]) == 0
    assert float(df.loc["9WYD", "min_dist_to_hsa_a"]) == pytest.approx(19.74, abs=0.05)
    # Echovirus 18 (9TF0) clashes with BOTH IgG-Fc and HSA
    assert int(df.loc["9TF0", "clashes_lt2_5a_igg_fc"]) > 1000
    assert int(df.loc["9TF0", "clashes_lt2_5a_hsa"]) > 500
    assert float(df.loc["9TF0", "min_dist_to_hsa_a"]) < 1.0


def test_small_molecules_bind_allosteric_b2m_hsa_proximal_pocket():
    df_sup = pd.read_csv(RESULTS / "pdb_4n0u_superposition_clashes.csv").set_index("pdb_id")
    df_abl = pd.read_csv(RESULTS / "pdb_fcrn_b2m_ablation.csv").set_index("pdb_id")
    for pdb in ("6C98", "6C99"):
        assert float(df_sup.loc[pdb, "jaccard_igg_fc"]) == 0.0
        assert float(df_sup.loc[pdb, "min_dist_to_igg_fc_a"]) > 20.0
        assert float(df_sup.loc[pdb, "min_dist_to_hsa_a"]) < 6.0
        assert float(df_abl.loc[pdb, "b2m_share_of_receptor_dsasa_pct"]) > 20.0


def test_small_mol_atom_sasa_exposes_c25_and_c10():
    df = pd.read_csv(RESULTS / "pdb_small_mol_atom_sasa.csv")
    top_eqy = df[df["pdb_id"] == "6C99"].sort_values("bound_sasa_a2", ascending=False).iloc[0]
    top_er7 = df[df["pdb_id"] == "6C98"].sort_values("bound_sasa_a2", ascending=False).iloc[0]
    assert top_eqy["atom_name"] == "C25"
    assert top_er7["atom_name"] == "C10"


# ---------------------------------------------------------------------------
# 3. Genetics, ClinVar & Multi-Cohort GEO Regression Tests
# ---------------------------------------------------------------------------

def test_clinvar_reconciliation_100pct_uniprot_verified():
    df = pd.read_csv(RESULTS / "genomics_clinical_variants.csv")
    assert len(df) >= 10
    assert df["uniprot_residue_verified"].all()
    assert "VCV000017740" in set(df["clinvar_accession"])
    assert "VCV000031907" in set(df["clinvar_accession"])
    assert int(df.loc[df["gene"] == "FCGRT", "gene_clinvar_plp_single_gene"].iloc[0]) == 0
    assert int(df.loc[df["gene"] == "B2M", "gene_clinvar_plp_single_gene"].iloc[0]) > 0
    assert int(df.loc[df["gene"] == "ALB", "alb_plp_analbuminemia_count"].iloc[0]) == 8


def test_geo_four_cohorts_62_unique_donors_and_kozicky_panel():
    df_sum = pd.read_csv(RESULTS / "geo_cohort_summary.csv").set_index("cohort")
    assert set(df_sum.index) == {"GSE327102", "GSE85452", "GSE103974", "GSE263220"}
    assert int(df_sum.loc["GSE327102", "unique_donors"]) == 10
    # GSE85452 deduplicated from 25 raw arrays to 23 unique donors (both C_MG_108_CD14 2 & F49O_CD14 collapsed)
    assert int(df_sum.loc["GSE85452", "raw_samples"]) == 25
    assert int(df_sum.loc["GSE85452", "unique_donors"]) == 23
    assert int(df_sum.loc["GSE85452", "n_case_or_pairs"]) == 12
    assert int(df_sum.loc["GSE85452", "n_control"]) == 11
    assert int(df_sum["unique_donors"].sum()) == 62
    assert int(df_sum.loc["GSE327102", "genes_tested"]) == 35
    df_geo = pd.read_csv(RESULTS / "geo_fcrn_myeloid_validation.csv")
    assert df_geo["fdr_q"].notna().all()
    g327 = df_geo[df_geo["cohort"] == "GSE327102"]
    koz_genes = {"CALM1", "CALM2", "CALM3", "PIK3CD", "AKT1", "MAPK1", "MAPK3", "ATG5", "ATG7", "ATG16L1", "RUBCN"}
    assert koz_genes.issubset(set(g327["gene"]))


def test_gse327102_bulk_monocyte_markers_stable():
    df_cell = pd.read_csv(RESULTS / "geo_cell_composition_audit.csv").set_index("gene")
    assert abs(float(df_cell.loc["CD14", "paired_log2fc"])) < 0.05
    assert float(df_cell.loc["CD14", "paired_t_p"]) > 0.50


# ---------------------------------------------------------------------------
# 4. 2026 FDA Labels & Disjoint FAERS + init_fda_dt + Non-Vacuous DDI Tests
# ---------------------------------------------------------------------------

def test_fda_labels_indications_effective_dates_and_warnings():
    df = pd.read_csv(RESULTS / "fda_label_warnings.csv").set_index("brand")
    assert len(df) == 7
    assert int(df.loc["VYVGART HYTRULO", "n_fda_indications"]) == 2
    assert int(df.loc["IMAAVY", "n_fda_indications"]) == 2
    assert bool(df.loc["IMAAVY", "indicated_waiha"]) is True
    assert bool(df.loc["RYSTIGGO", "sec5_aseptic_meningitis"]) is True
    assert bool(df.loc["IMAAVY", "sec6_or_12_lipid_cholesterol"]) is True
    assert df["spl_effective_date"].str.match(r"^\d{4}-\d{2}-\d{2}$").all()
    for c5 in ("ULTOMIRIS", "SOLIRIS", "ZILBRYSQ"):
        assert bool(df.loc[c5, "has_boxed_warning"]) is True
    for fcrn in ("VYVGART", "VYVGART HYTRULO", "RYSTIGGO", "IMAAVY"):
        assert bool(df.loc[fcrn, "has_boxed_warning"]) is False


def test_faers_roz_vs_efg_and_init_fda_dt_sensitivity():
    df = pd.read_csv(RESULTS / "faers_head_to_head_endpoints.csv")
    ps = df[df["indication_tier"] == "drug_entry_suspect_char1"]
    am = ps[(ps["comparison_id"] == "MG_roz_vs_efg") & (ps["endpoint_id"] == "aseptic_meningitis_pt")].iloc[0]
    ha = ps[(ps["comparison_id"] == "MG_roz_vs_efg") & (ps["endpoint_id"] == "headache_pt")].iloc[0]
    assert int(am["n_a_events"]) == 10 and int(am["n_b_events"]) == 0
    assert float(am["fdr_bh"]) < 0.01
    assert float(ha["or_reported"]) > 3.5 and float(ha["fdr_bh"]) < 1e-10
    # Verify init_fda_dt >= 2025-04-29 sensitivity removes historical C5 follow-ups
    meta = json.loads((RESULTS / "faers_summary.json").read_text(encoding="utf-8"))
    assert int(meta["post_imaavy_c5_ps_init_fda_dt"]) < int(meta["post_imaavy_c5_ps_fda_dt"]) - 1000
    assert int(meta["n_broad_albumin_fcrn_mg_reports"]) == 3
    nipo_c5_init = ps[(ps["comparison_id"] == "MG_nipo_vs_c5_init_sens") & (ps["endpoint_id"] == "aseptic_meningitis_pt")].iloc[0]
    assert int(nipo_c5_init["n_a_events"]) == 2 and int(nipo_c5_init["n_b_total"]) < 3200


def test_faers_ddi_non_vacuous_negative_controls_cleanly_null():
    """Both negative controls must have positive event rates in exposed, index-only,
    and background arms (non-vacuous) while remaining statistically null."""
    df = pd.read_csv(RESULTS / "faers_ddi_forensics.csv")
    negs = df[df["negative_control"] == True]
    assert len(negs) == 2
    assert (negs["n_exposed_events"] > 0).all()
    assert (negs["n_index_without_codrug_events"] > 20).all()
    assert (negs["background_codrug_without_index_events"] > 20).all()
    assert negs["or_reported"].notna().all()
    assert (negs["fisher_p"] > 0.25).all()
    assert (negs["fdr_bh"] > 0.25).all()


def test_faers_query_alignment_100pct():
    df = pd.read_csv(RESULTS / "faers_query_alignment.csv")
    assert (df["n_misaligned"] == 0).all()
    assert (df["alignment_fraction"] == 1.0).all()


# ---------------------------------------------------------------------------
# 5. Crystal-Verified Chiral (R)-Dihydro RDKit & Cladribine CHEMBL1619 Tests
# ---------------------------------------------------------------------------

def test_rdkit_chiral_dihydro_probes_and_cladribine_chembl1619():
    df = pd.read_csv(RESULTS / "rdkit_reference_compounds.csv").set_index("name")
    assert len(df) == 11
    assert df["inchikey_connectivity_verified"].all()
    assert df.loc["Cladribine", "chembl_or_pdb_id"] == "CHEMBL1619"
    # Verify corrected chiral (R)-4,7-dihydro scaffolds for UCB-84 (6C98) & UCB-303 (6C99)
    for probe, min_mw in [("UCB-84 (ER7)", 272.0), ("UCB-303 (EQY)", 369.0)]:
        r = df.loc[probe]
        assert float(r["mw"]) > min_mw
        assert int(r["hbd"]) >= 1
        assert int(r["n_chiral_centers"]) == 1
        assert int(r["n_unassigned_chiral"]) == 0
        assert "(R)" in str(r["cip_descriptor_note"])
        assert int(r["pains_count"]) == 0
        assert int(r["brenk_count"]) == 0


def test_rdkit_mmp_hypotheses_chiral_ro5_zero_alerts_and_clogp_improving():
    df = pd.read_csv(RESULTS / "rdkit_fcrn_mmp_hypotheses.csv")
    assert len(df) == 6
    assert (df["lipinski_violations"] == 0).all()
    assert (df["pains_count"] == 0).all()
    assert (df["brenk_count"] == 0).all()
    assert (df["hbd"] >= 1).all()
    assert (df["n_chiral_centers"] == 1).all()
    assert (df["n_unassigned_chiral"] == 0).all()
    assert df["cip_descriptor_note"].str.contains(r"\(R\)").all()
    assert (df["delta_clogp_vs_parent"] < 0.0).all()
    assert (df["qed"] >= 0.60).all()


# ---------------------------------------------------------------------------
# 6. Repository Hygiene (Text + PNG + PDF Streams), Live PubMed & Citations
# ---------------------------------------------------------------------------

def test_all_python_scripts_compile_cleanly():
    py_files = [p for p in ROOT.rglob("*.py") if ".cache" not in p.parts and "__pycache__" not in p.parts]
    assert len(py_files) >= 8
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)


def test_zero_hardcoded_local_user_paths_in_text_pngs_and_pdf():
    pat_str = "(" + "/Us" + "ers/[A-Za-z0-9._-]+|" + "/ho" + "me/[A-Za-z0-9._-]+|" + "mac" + "studio)"
    path_re = re.compile(pat_str, re.I)
    path_bytes_re = re.compile(pat_str.encode("ascii"), re.I)
    skip = {".cache", "__pycache__", ".git", ".pytest_cache"}
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(s in p.parts for s in skip) or p.name == "PI_Outreach_Email_Draft.md":
            continue
        if p.suffix.lower() in {".py", ".md", ".csv", ".json", ".cff", ".txt", ".yml"}:
            txt = p.read_text(encoding="utf-8", errors="replace")
            assert not path_re.search(txt), f"Local path/user leak in {p.relative_to(ROOT)}"
        elif p.suffix.lower() == ".png":
            raw = p.read_bytes()
            assert not path_bytes_re.search(raw), f"Local path/user leak in PNG bytes: {p.relative_to(ROOT)}"
        elif p.suffix.lower() == ".pdf":
            raw = p.read_bytes()
            assert not path_bytes_re.search(raw), f"Local path/user leak in PDF raw bytes: {p.relative_to(ROOT)}"
            doc = pymupdf.open(p)
            meta_blob = json.dumps(doc.metadata or {})
            assert not path_re.search(meta_blob), f"Local path/user leak in PDF metadata: {meta_blob}"
            for page in doc:
                assert not path_re.search(page.get_text()), "Local path/user leak in PDF page text"
            doc.close()


def test_figure_script_does_not_reference_cache():
    txt = (ROOT / "scripts" / "05_generate_figures.py").read_text(encoding="utf-8")
    assert ".cache" not in txt


def test_deliverables_and_four_figures_exist():
    assert MD_PATH.exists() and MD_PATH.stat().st_size > 15_000
    assert PDF_PATH.exists() and PDF_PATH.stat().st_size > 500_000
    figs = sorted(FIGURES.glob("fig*.png"))
    assert len(figs) == 4
    for f in figs:
        assert f.stat().st_size > 100_000


def test_manuscript_readability_and_live_pubmed_references():
    txt = MD_PATH.read_text(encoding="utf-8")
    # Never cite retracted PMID 42422757 or phantom co-authors
    assert "42422757" not in txt
    for phantom in ("Ozawa Y", "Onishi Y", "Kojima Y", "Sivasubramanian A", "Yue L", ":70465"):
        assert phantom not in txt, f"Phantom bibliographic token found: {phantom}"
    assert "Nat Commun. 2026;17(1):3799" in txt
    assert "Methylome and transcriptome profiling in Myasthenia Gravis monozygotic twins" in txt
    assert "FOSL1-mediated LINC01566 negatively regulates CD4+ T-cell activation in myasthenia gravis" in txt

    title_words = len(txt.splitlines()[0].lstrip("# ").split())
    assert title_words <= 18
    abs_m = re.search(r"^##\s+Abstract\s*\n(.*?)(?=\n##\s+|\n---)", txt, flags=re.S | re.M)
    assert abs_m is not None
    assert 150 <= len(abs_m.group(1).split()) <= 250
    prose = re.split(r"^##\s+Data and Code Availability", txt, maxsplit=1, flags=re.M)[0]
    prose_lines = [l for l in prose.splitlines() if not l.lstrip().startswith(("|", "#", ">", "---"))]
    assert len(re.findall(r"`[^`\n]{1,60}`", "\n".join(prose_lines))) == 0


def test_vancouver_citations_sequential_and_complete():
    txt = MD_PATH.read_text(encoding="utf-8")
    body, refs = re.split(r"^##\s+References\s*$", txt, maxsplit=1, flags=re.M)
    ref_nums = [int(m) for m in re.findall(r"^(\d+)\.\s+", refs, flags=re.M)]
    assert ref_nums == list(range(1, len(ref_nums) + 1))
    assert len(ref_nums) >= 25
    for z in ("10.5281/zenodo.24915213", "10.5281/zenodo.24919554", "10.5281/zenodo.24925603", "10.5281/zenodo.24935903"):
        assert z in refs
    body_pmids = set(re.findall(r"\bPMID[:\s]+(\d{7,9})\b", body))
    ref_pmids = set(re.findall(r"\bPMID[:\s]+(\d{7,9})\b", refs))
    assert body_pmids.issubset(ref_pmids)


def test_gitignore_excludes_cache_and_outreach_draft():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for req in (".cache", "__pycache__", "*.pyc", ".DS_Store", "PI_Outreach_Email_Draft.md"):
        assert req in gi
