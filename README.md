# FcRn Antagonist Translational Atlas

Passed internal AI review (2026-12-07).

[![Verified Reproducible](https://github.com/jmbailey-bio/FcRn-Antagonist-Translational-Atlas/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/FcRn-Antagonist-Translational-Atlas/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24943304.svg)](https://doi.org/10.5281/zenodo.24943304)

**Comparative Structural Epitopes, Genetics, Blood Transcriptomics, and Pharmacovigilance of FcRn Antagonists in Myasthenia Gravis**

- **Author:** Jacob M. Bailey (Independent Researcher, ORCID [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772))
- **Zenodo DOI:** [10.5281/zenodo.24943304](https://doi.org/10.5281/zenodo.24943304)
- **Preprint PDF:** [`FcRn_Antagonist_Translational_Atlas_Preprint.pdf`](FcRn_Antagonist_Translational_Atlas_Preprint.pdf)
- **Preprint Markdown:** [`FcRn_Antagonist_Translational_Atlas_Preprint.md`](FcRn_Antagonist_Translational_Atlas_Preprint.md)
- **Interactive Summary Page:** [https://jmbailey-bio.github.io/papers/fcrn-antagonists-autoimmune-igg.html](https://jmbailey-bio.github.io/papers/fcrn-antagonists-autoimmune-igg.html)

## Key Findings (100% Live-Verified Primary Data)

1. **Nine-Structure FcRn 3D Forensics (`results/pdb_4n0u_superposition_clashes.csv`):** All three FDA-approved FcRn antagonists bind exclusively to the IgG-Fc site with **0 static ASU HSA clashes** (HSA Jaccard 0.000). Both Fab stems point away from ASU HSA (**117.5°** for rozanolixizumab 6FGB; **129.8°** for nipocalimab 9MI6), and proximity flips against the 4N0U biological-assembly operator-2 HSA mate (**2.83 Å** for 9MI6 vs. **44.5 Å** for 6FGB), pointing to pH-independent bivalent mAb receptor turnover rather than static steric occlusion. Among 2026 viral structures, astrovirus 8 (9WYD; exact `_struct_ref_seq` RMSD **1.362 Å**, **2,047** IgG clashes) matches the IgG-Fc site already proved competitive in Ref. 13, whereas echovirus 18 (9TF0) clashes with both IgG1-Fc and HSA (**969** protomer clashes; 5/60 capsid operators).
2. **First-Wave 2024Q3–2026Q3 Disjoint MG FAERS (`results/faers_head_to_head_endpoints.csv`):** Across **7,614** index-biologic cases within **11,297** deduplicated MG/CIDP reports, rozanolixizumab shows strong enrichment for aseptic meningitis (**10/806** vs. **0/827** on efgartigimod, median age **39.0 yr**) and headache (**OR 4.37**). First-wave nipocalimab (`IMAAVY`, approved 2025-04-29) logged **2/145 (1.38%)** aseptic meningitis reports alongside Section 6 fasting cholesterol elevations (24%), with findings preserved under `init_fda_dt >= 2025-04-29` sensitivity (`C5 PS: 4,284 → 3,056`). Both non-vacuous DDI negative controls were null (`OR 0.98`, `p = 1.000`; `OR 1.68`, `p = 0.357`).
3. **Human Genetics & Four MG Transcriptomic Cohorts (`results/geo_fcrn_myeloid_validation.csv`):** *B2M* disruption phenocopies dual IgG/albumin loss whereas *FCGRT* carries **0** single-gene P/LP ClinVar variants. Across **62** unique donors (`GSE85452` fully deduplicated `25→23`), Week-4 paired efgartigimod blood RNA-seq (`GSE327102`, *n* = 10 pairs on stable background immunotherapies) showed all **11** Kozicky FcγR-independent genes flat (*p* ≥ 0.206) and **0/35** genes surviving BH FDR (*q* ≥ 0.269).
4. **Crystal-Verified Chiral (*R*)-Dihydro Probe Chemistry (`results/rdkit_fcrn_mmp_hypotheses.csv`):** Correcting the RCSB CCD aromatization bug on `6C98`/`6C99` restores the (*R*)-4,7-dihydro scaffold (MW **272.3 / 369.3 Da**, HBD = 1) of these pH 3.0 HSA-corridor chemical probes (which lack IgG-FRET inhibition); six chiral (*R*)-dihydro MMP polarity benchmarks span TPSA **84.7–105.0 Å²** and reduce cLogP by **0.43–1.88** units with 0 Lipinski, PAINS, or Brenk alerts.

## Reproduction

```bash
pip install -r requirements.txt
python3 scripts/01_genomics_and_geo_cohorts.py
python3 scripts/02b_faers_ascii_and_dailymed.py
python3 scripts/03_pdb_fcrn_structural_forensics.py
python3 scripts/04_rdkit_fcrn_small_mol_benchmark.py
python3 scripts/05_generate_figures.py
python3 scripts/06_compose_preprint.py
python3 build_pdf.py
pytest -q
```
