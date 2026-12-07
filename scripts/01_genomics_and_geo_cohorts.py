#!/usr/bin/env python3
"""Open Targets v4 genetics, gnomAD constraint, UniProtKB domain features,
ClinVar-to-UniProt Mendelian phenocopy reconciliation, and four human
myasthenia gravis / paired efgartigimod transcriptomic cohorts.

All values are fetched and computed live from primary public APIs/archives:
  - Open Targets Platform v4 GraphQL API (target-disease scores & gnomAD constraint)
  - UniProtKB REST API (canonical sequences & domain annotations)
  - NCBI ClinVar E-utilities (Mendelian phenocopy & neuromuscular variants)
  - NCBI GEO (GSE327102 paired efgartigimod RNA-seq; GSE85452 CD14+ monocytes;
    GSE103974 MG thymus GC+ vs GC-; GSE263220 MG vs healthy PBMCs)

Zero local user paths are hardcoded anywhere in this script.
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
GEO_CACHE = ROOT / ".cache" / "geo"
RESULTS = ROOT / "results"
CACHE.mkdir(parents=True, exist_ok=True)
GEO_CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

USER_AGENT = "FcRn-Antagonist-Translational-Atlas/1.0 (academic)"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = USER_AGENT
Z95 = 1.959963984540054

# Genes for Open Targets disease association and gnomAD constraint
OT_GENES = ["FCGRT", "B2M", "ALB", "CHRNA1", "MUSK", "LRP4", "C5", "FCGR2B", "FCGR3A"]

# Autoimmune IgG-mediated diseases (clinical label, query string, accepted ontology substrings)
DISEASE_QUERIES = [
    ("myasthenia gravis", "myasthenia gravis", ["myasthenia gravis"]),
    (
        "CIDP",
        "chronic inflammatory demyelinating polyneuropathy",
        [
            "chronic inflammatory demyelinating polyneuropathy",
            "chronic inflammatory demyelinating polyradiculoneuropathy",
        ],
    ),
    (
        "immune thrombocytopenia",
        "immune thrombocytopenia",
        ["immune thrombocytopenia", "idiopathic thrombocytopenic purpura", "immune thrombocytopenic purpura"],
    ),
    ("systemic lupus erythematosus", "systemic lupus erythematosus", ["systemic lupus erythematosus"]),
    ("Sjogren syndrome", "Sjogren syndrome", ["sjogren syndrome", "sjögren syndrome", "sjogren disease"]),
    ("pemphigus vulgaris", "pemphigus vulgaris", ["pemphigus vulgaris"]),
    ("bullous pemphigoid", "bullous pemphigoid", ["bullous pemphigoid"]),
    (
        "neuromyelitis optica",
        "neuromyelitis optica",
        ["neuromyelitis optica", "neuromyelitis optica spectrum disorder"],
    ),
]

UNIPROT_MAP = {
    "FCGRT": "P55899",
    "B2M": "P61769",
    "CHRNA1": "P02708",
    "MUSK": "O15146",
    "ALB": "P02768",
}

# Pre-specified 35-gene FcRn-myeloid validation panel:
#   - 11 FcgammaR-independent FcRn-myeloid signaling genes from Kozicky/Blumberg (PMID:43083662)
#   - 24 canonical FcRn/FcgammaR, myeloid effector, B/plasma-cell, and complement genes
PANEL_MODULES: dict[str, str] = {
    "CALM1": "FcRn_Kozicky_FcR_indep",
    "CALM2": "FcRn_Kozicky_FcR_indep",
    "CALM3": "FcRn_Kozicky_FcR_indep",
    "PIK3CD": "FcRn_Kozicky_FcR_indep",
    "AKT1": "FcRn_Kozicky_FcR_indep",
    "MAPK1": "FcRn_Kozicky_FcR_indep",
    "MAPK3": "FcRn_Kozicky_FcR_indep",
    "ATG5": "FcRn_Kozicky_FcR_indep",
    "ATG7": "FcRn_Kozicky_FcR_indep",
    "ATG16L1": "FcRn_Kozicky_FcR_indep",
    "RUBCN": "FcRn_Kozicky_FcR_indep",
    "FCGRT": "FcRn_Canonical_FcgR",
    "B2M": "FcRn_Canonical_FcgR",
    "FCGR1A": "FcRn_Canonical_FcgR",
    "FCGR2A": "FcRn_Canonical_FcgR",
    "FCGR2B": "FcRn_Canonical_FcgR",
    "FCGR3A": "FcRn_Canonical_FcgR",
    "SYK": "FcRn_Canonical_FcgR",
    "TYROBP": "FcRn_Canonical_FcgR",
    "IL1B": "Myeloid_effector",
    "TNF": "Myeloid_effector",
    "CCL2": "Myeloid_effector",
    "CXCL8": "Myeloid_effector",
    "NFKBIA": "Myeloid_effector",
    "CD14": "Myeloid_effector",
    "CD68": "Myeloid_effector",
    "MS4A1": "B_plasma_IgG",
    "CD19": "B_plasma_IgG",
    "CD79A": "B_plasma_IgG",
    "MZB1": "B_plasma_IgG",
    "IGHG1": "B_plasma_IgG",
    "TNFRSF17": "B_plasma_IgG",
    "C1QA": "Complement_axis",
    "C5AR1": "Complement_axis",
    "C3": "Complement_axis",
}
PANEL_GENES = list(PANEL_MODULES.keys())

# Bulk-blood cell-composition markers for GSE327102 paired blood audit
LINEAGE_MARKERS: dict[str, str] = {
    "CD14": "Monocyte",
    "LYZ": "Monocyte",
    "VCAN": "Monocyte",
    "FCGR3A": "Nonclassical_monocyte",
    "CSF3R": "Neutrophil",
    "S100A8": "Neutrophil",
    "FCGR3B": "Neutrophil",
    "CD3D": "T_cell",
    "CD3E": "T_cell",
    "IL7R": "T_cell",
    "MS4A1": "B_cell",
    "CD19": "B_cell",
    "CD79A": "B_cell",
    "MZB1": "Plasmablast",
    "JCHAIN": "Plasmablast",
    "IGHG1": "Plasmablast",
    "NKG7": "NK_cell",
    "GNLY": "NK_cell",
}

ALL_QUERY_GENES = sorted(set(PANEL_GENES) | set(LINEAGE_MARKERS.keys()) | set(OT_GENES))

AA3 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*",
}

CLINVAR_QUERIES = [
    {
        "gene": "B2M",
        "uniprot": "P61769",
        "phenotype_context": "Familial hypercatabolic hypoproteinemia (IgG + albumin depletion)",
        "search": "B2M[gene] AND Ala11Pro",
        "expected_token": "p.Ala11Pro",
        "legacy_mature_alias": "Signal peptide Ala11Pro (precursor pos 11)",
        "mature_offset": 20,
    },
    {
        "gene": "B2M",
        "uniprot": "P61769",
        "phenotype_context": "Hereditary systemic beta-2-microglobulin amyloidosis (OMIM 0-star; ClinVar 1-star trait: Non-Hodgkin lymphoma)",
        "search": "B2M[gene] AND Asp96Asn",
        "expected_token": "p.Asp96Asn",
        "legacy_mature_alias": "Mature Asp76Asn (precursor pos 96)",
        "mature_offset": 20,
    },
    {
        "gene": "B2M",
        "uniprot": "P61769",
        "phenotype_context": "B2M translation start-loss (MHC-I / FcRn loss-of-function)",
        "search": "B2M[gene] AND Met1Thr",
        "expected_token": "p.Met1Thr",
        "legacy_mature_alias": "Initiation codon Met1Thr",
        "mature_offset": 20,
    },
    {
        "gene": "FCGRT",
        "uniprot": "P55899",
        "phenotype_context": "FCGRT alpha-1 domain missense VUS",
        "search": "FCGRT[gene] AND Ala68Val",
        "expected_token": "p.Ala68Val",
        "legacy_mature_alias": "Mature Ala45Val (precursor pos 68)",
        "mature_offset": 23,
    },
    {
        "gene": "FCGRT",
        "uniprot": "P55899",
        "phenotype_context": "FCGRT alpha-2 domain missense VUS",
        "search": "FCGRT[gene] AND Arg194His",
        "expected_token": "p.Arg194His",
        "legacy_mature_alias": "Mature Arg171His (precursor pos 194)",
        "mature_offset": 23,
    },
    {
        "gene": "FCGRT",
        "uniprot": "P55899",
        "phenotype_context": "FCGRT transmembrane/cytoplasmic VUS",
        "search": "FCGRT[gene] AND Leu343Phe",
        "expected_token": "p.Leu343Phe",
        "legacy_mature_alias": "Mature Leu320Phe (precursor pos 343)",
        "mature_offset": 23,
    },
    {
        "gene": "CHRNA1",
        "uniprot": "P02708",
        "phenotype_context": "Congenital myasthenic syndrome (AChR alpha-1 extracellular)",
        "search": "CHRNA1[gene] AND Ala142Val",
        "expected_token": "p.Ala142Val",
        "legacy_mature_alias": "Mature Ala122Val (precursor pos 142)",
        "mature_offset": 20,
    },
    {
        "gene": "CHRNA1",
        "uniprot": "P02708",
        "phenotype_context": "Congenital myasthenic syndrome (AChR alpha-1 nonsense)",
        "search": "CHRNA1[gene] AND Tyr147Ter",
        "expected_token": "p.Tyr147Ter",
        "legacy_mature_alias": "Mature Tyr127Ter (precursor pos 147)",
        "mature_offset": 20,
    },
    {
        "gene": "MUSK",
        "uniprot": "P02708" if False else "O15146",
        "phenotype_context": "Congenital myasthenic syndrome (MuSK tyrosine kinase domain)",
        "search": "MUSK[gene] AND Lys720Glu",
        "expected_token": "p.Lys720Glu",
        "legacy_mature_alias": "Kinase domain Lys720Glu",
        "mature_offset": 23,
    },
    {
        "gene": "MUSK",
        "uniprot": "O15146",
        "phenotype_context": "Congenital myasthenic syndrome (MuSK Ig-like domain nonsense)",
        "search": "MUSK[gene] AND Trp61Ter",
        "expected_token": "p.Trp61Ter",
        "legacy_mature_alias": "Ig1 domain Trp61Ter",
        "mature_offset": 23,
    },
    {
        "gene": "ALB",
        "uniprot": "P02768",
        "phenotype_context": "Congenital analbuminemia (compensatory hyperlipidemia)",
        "search": "ALB[gene] AND Gln409Ter",
        "expected_token": "p.Gln409Ter",
        "legacy_mature_alias": "Mature Gln385Ter (precursor pos 409)",
        "mature_offset": 24,
    },
    {
        "gene": "ALB",
        "uniprot": "P02768",
        "phenotype_context": "Congenital analbuminemia (propeptide Arg24Ter)",
        "search": "ALB[gene] AND Arg24Ter",
        "expected_token": "p.Arg24Ter",
        "legacy_mature_alias": "Propeptide Arg24Ter",
        "mature_offset": 24,
    },
]


def http_json(
    url: str,
    cache_name: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    sleep_s: float = 0.25,
) -> Any:
    cfile = CACHE / cache_name
    if cfile.exists():
        return json.loads(cfile.read_text(encoding="utf-8"))
    last: Exception | None = None
    for attempt in range(5):
        time.sleep(sleep_s * (attempt + 1))
        try:
            if method == "POST":
                resp = SESSION.post(url, json=body, timeout=60)
            else:
                resp = SESSION.get(url, params=params, timeout=60)
            if resp.status_code in (429, 500, 502, 503, 504):
                last = RuntimeError(f"HTTP {resp.status_code} for {url}")
                continue
            resp.raise_for_status()
            payload = resp.json()
            cfile.write_text(json.dumps(payload), encoding="utf-8")
            return payload
        except Exception as exc:
            last = exc
    raise RuntimeError(f"HTTP JSON request failed for {url}: {last}")


def download_file(url: str, dest: Path, timeout: int = 180) -> Path:
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for attempt in range(4):
        try:
            resp = SESSION.get(url, timeout=timeout, stream=True)
            resp.raise_for_status()
            with dest.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=131072):
                    if chunk:
                        fh.write(chunk)
            if dest.stat().st_size < 100:
                raise RuntimeError(f"Truncated download from {url}")
            return dest
        except Exception as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Download failed for {url}: {last}")


# ---------------------------------------------------------------------------
# 1. Open Targets Platform v4 GraphQL (Associations, Constraint, Tractability)
# ---------------------------------------------------------------------------

def resolve_ot_genes(symbols: list[str]) -> dict[str, str]:
    query = """
    query($qs: String!) {
      search(queryString: $qs, entityNames: ["target"], page: {index: 0, size: 8}) {
        hits { id name }
      }
    }
    """
    out: dict[str, str] = {}
    for sym in symbols:
        res = http_json(
            "https://api.platform.opentargets.org/api/v4/graphql",
            f"ot_gene_{sym}.json",
            method="POST",
            body={"query": query, "variables": {"qs": sym}},
            sleep_s=0.12,
        )
        hits = res["data"]["search"]["hits"]
        chosen = next((h for h in hits if h["name"] == sym and str(h["id"]).startswith("ENSG")), None)
        if chosen is None:
            raise RuntimeError(f"Open Targets gene resolution failed for {sym}: {hits}")
        out[sym] = chosen["id"]
    return out


def resolve_ot_diseases() -> list[dict[str, str]]:
    query = """
    query($qs: String!) {
      search(queryString: $qs, entityNames: ["disease"], page: {index: 0, size: 10}) {
        hits { id name }
      }
    }
    """
    rows: list[dict[str, str]] = []
    for clinical, qs, accepted in DISEASE_QUERIES:
        slug = re.sub(r"[^a-z0-9]+", "_", clinical.lower()).strip("_")
        res = http_json(
            "https://api.platform.opentargets.org/api/v4/graphql",
            f"ot_disease_{slug}.json",
            method="POST",
            body={"query": query, "variables": {"qs": qs}},
            sleep_s=0.15,
        )
        hits = res["data"]["search"]["hits"]
        chosen = None
        for hit in hits:
            name_low = str(hit["name"]).lower().replace("'", "").replace("’", "")
            if any(acc in name_low for acc in accepted):
                chosen = hit
                break
        if chosen is None:
            raise RuntimeError(f"Open Targets disease resolution failed for {clinical}: {hits}")
        rows.append(
            {
                "clinical_name": clinical,
                "disease_id": chosen["id"],
                "ontology_name": chosen["name"],
            }
        )
    return rows


def fetch_opentargets(genes: dict[str, str], diseases: list[dict[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    disease_ids = [d["disease_id"] for d in diseases]
    query = """
    query($id: String!, $bs: [String!]) {
      target(ensemblId: $id) {
        id
        approvedSymbol
        approvedName
        geneticConstraint { constraintType score exp obs oe oeLower oeUpper }
        tractability { label modality value }
        safetyLiabilities { event datasource }
        associatedDiseases(Bs: $bs, page: {index: 0, size: 25}) {
          count
          rows { disease { id name } score datatypeScores { id score } }
        }
      }
    }
    """
    assoc_rows: list[dict[str, Any]] = []
    const_rows: list[dict[str, Any]] = []

    for sym in OT_GENES:
        ensg = genes[sym]
        res = http_json(
            "https://api.platform.opentargets.org/api/v4/graphql",
            f"ot_target_full_{sym}.json",
            method="POST",
            body={"query": query, "variables": {"id": ensg, "bs": disease_ids}},
            sleep_s=0.18,
        )
        t = res["data"]["target"]
        if t["approvedSymbol"] != sym:
            raise RuntimeError(f"Approved symbol mismatch for {sym}: {t['approvedSymbol']}")
        gc = {c["constraintType"]: c for c in (t.get("geneticConstraint") or [])}
        lof = gc.get("lof") or {}
        mis = gc.get("mis") or {}
        syn = gc.get("syn") or {}

        tract = t.get("tractability") or []
        sm_clin = any(x["modality"] == "SM" and x["label"] == "Approved Drug" and x["value"] for x in tract)
        sm_bind = any(x["modality"] == "SM" and x["label"] in ("High-Quality Ligand", "High-Quality Pocket") and x["value"] for x in tract)
        ab_clin = any(x["modality"] == "AB" and x["label"] == "Approved Drug" and x["value"] for x in tract)
        ab_acc = any(x["modality"] == "AB" and x["label"] in ("UniProt loc high conf", "GO CC high conf") and x["value"] for x in tract)
        oc_clin = any(x["modality"] == "OC" and x["label"] == "Approved Drug" and x["value"] for x in tract)
        safety_events = sorted({str(x.get("event") or "") for x in (t.get("safetyLiabilities") or []) if x.get("event")})

        def _r(val: Any, nd: int = 4) -> float:
            return round(float(val), nd) if val is not None else float("nan")

        const_rows.append(
            {
                "gene": sym,
                "ensembl_id": ensg,
                "approved_name": t.get("approvedName") or "",
                "gnomad_lof_oe": _r(lof.get("oe")),
                "gnomad_loeuf": _r(lof.get("oeUpper")),
                "gnomad_pli": round(float(lof["score"]), 6) if lof.get("score") is not None else float("nan"),
                "gnomad_lof_obs": lof.get("obs"),
                "gnomad_lof_exp": _r(lof.get("exp"), 2),
                "gnomad_mis_z": _r(mis.get("score")),
                "gnomad_mis_oe": _r(mis.get("oe")),
                "gnomad_syn_z": _r(syn.get("score")),
                "tract_ab_approved": ab_clin,
                "tract_ab_accessible": ab_acc,
                "tract_sm_approved": sm_clin,
                "tract_sm_ligand_or_pocket": sm_bind,
                "tract_other_approved": oc_clin,
                "safety_liability_count": len(safety_events),
                "safety_liabilities_sample": "; ".join(safety_events[:5]),
            }
        )

        by_id = {row["disease"]["id"]: row for row in (t.get("associatedDiseases", {}).get("rows") or [])}
        for dis in diseases:
            row = by_id.get(dis["disease_id"])
            dt = {d["id"]: round(float(d["score"]), 6) for d in (row.get("datatypeScores") or [])} if row else {}
            known_drug_score = dt.get("known_drug", dt.get("clinical", 0.0))
            assoc_rows.append(
                {
                    "gene": sym,
                    "ensembl_id": ensg,
                    "disease_id": dis["disease_id"],
                    "clinical_name": dis["clinical_name"],
                    "ontology_name": dis["ontology_name"],
                    "ot_overall_score": round(float(row["score"]), 6) if row else 0.0,
                    "association_present": bool(row),
                    "genetic_association": dt.get("genetic_association", 0.0),
                    "known_drug_or_clinical": known_drug_score,
                    "literature": dt.get("literature", 0.0),
                    "rna_expression": dt.get("rna_expression", 0.0),
                    "animal_model": dt.get("animal_model", 0.0),
                    "affected_pathway": dt.get("affected_pathway", 0.0),
                    "somatic_mutation": dt.get("somatic_mutation", 0.0),
                }
            )

    df_assoc = pd.DataFrame(assoc_rows)
    df_const = pd.DataFrame(const_rows)
    df_assoc.to_csv(RESULTS / "genomics_opentargets.csv", index=False)
    df_const.to_csv(RESULTS / "genomics_target_constraint.csv", index=False)
    return df_assoc, df_const


# ---------------------------------------------------------------------------
# 2. UniProtKB Domain Features & ClinVar Reconciliation
# ---------------------------------------------------------------------------

def fetch_uniprot_features() -> tuple[pd.DataFrame, dict[str, str]]:
    feature_types = {
        "Signal",
        "Propeptide",
        "Chain",
        "Domain",
        "Transmembrane",
        "Topological domain",
        "Glycosylation",
        "Disulfide bond",
        "Binding site",
        "Active site",
    }
    rows: list[dict[str, Any]] = []
    seqs: dict[str, str] = {}
    for sym, acc in UNIPROT_MAP.items():
        data = http_json(
            f"https://rest.uniprot.org/uniprotkb/{acc}.json",
            f"uniprot_{acc}.json",
            sleep_s=0.15,
        )
        seq = data["sequence"]["value"]
        seqs[acc] = seq
        plen = int(data["sequence"]["length"])
        for feat in data.get("features") or []:
            ftype = feat.get("type", "")
            if ftype not in feature_types:
                continue
            loc = feat.get("location") or {}
            start = (loc.get("start") or {}).get("value")
            end = (loc.get("end") or {}).get("value")
            rows.append(
                {
                    "gene": sym,
                    "uniprot_accession": acc,
                    "protein_length_aa": plen,
                    "feature_type": ftype,
                    "start_aa": start,
                    "end_aa": end,
                    "description": feat.get("description") or "",
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "uniprot_domain_features.csv", index=False)
    return df, seqs


def _clinvar_gene_counts(gene: str) -> dict[str, int]:
    res_all = http_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        f"cv_cnt_all_{gene}.json",
        params={"db": "clinvar", "term": f"{gene}[gene]", "retmode": "json", "retmax": 1},
        sleep_s=0.38,
    )
    res_plp = http_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        f"cv_cnt_plp_sg_{gene}.json",
        params={
            "db": "clinvar",
            "term": f'{gene}[gene] AND ("clinsig pathogenic"[Properties] OR "clinsig likely pathogenic"[Properties]) AND "single gene"[Properties]',
            "retmode": "json",
            "retmax": 1,
        },
        sleep_s=0.38,
    )
    return {
        "clinvar_total_records": int(res_all["esearchresult"]["count"]),
        "clinvar_plp_single_gene_records": int(res_plp["esearchresult"]["count"]),
        "clinvar_plp_single_gene_ids": list(res_plp["esearchresult"].get("idlist") or []),
    }


def _clinvar_alb_plp_breakdown() -> dict[str, int]:
    """Audit exact ALB single-gene P/LP breakdown (analbuminemia traits vs SNV vs indel/dup)."""
    res_plp = http_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        "cv_cnt_plp_sg_ALB_ids.json",
        params={
            "db": "clinvar",
            "term": 'ALB[gene] AND ("clinsig pathogenic"[Properties] OR "clinsig likely pathogenic"[Properties]) AND "single gene"[Properties]',
            "retmode": "json",
            "retmax": 100,
        },
        sleep_s=0.38,
    )
    ids = list(res_plp["esearchresult"].get("idlist") or [])
    if not ids:
        return {"alb_plp_total": 0, "alb_plp_analbuminemia": 0, "alb_plp_snv": 0, "alb_plp_non_snv": 0}
    esum = http_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
        "cv_esum_plp_sg_ALB_all.json",
        params={"db": "clinvar", "id": ",".join(ids), "retmode": "json"},
        sleep_s=0.38,
    )["result"]
    n_analb = 0
    n_snv = 0
    for cid in ids:
        rec = esum.get(cid)
        if not isinstance(rec, dict):
            continue
        g = rec.get("germline_classification") or {}
        traits = " ".join(str(t.get("trait_name") or "") for t in (g.get("trait_set") or [])).lower()
        if "analbumin" in traits:
            n_analb += 1
        vtype = str(((rec.get("variation_set") or [{}])[0]).get("variant_type") or "").lower()
        if "single nucleotide" in vtype:
            n_snv += 1
    return {
        "alb_plp_total": len(ids),
        "alb_plp_analbuminemia": n_analb,
        "alb_plp_snv": n_snv,
        "alb_plp_non_snv": len(ids) - n_snv,
    }


def fetch_clinvar_reconciliation(uniprot_seqs: dict[str, str], uniprot_df: pd.DataFrame) -> pd.DataFrame:
    # Summarize gene-level ClinVar single-gene pathogenic/likely pathogenic counts first
    gene_counts = {g: _clinvar_gene_counts(g) for g in ["FCGRT", "B2M", "CHRNA1", "MUSK", "ALB"]}
    alb_bd = _clinvar_alb_plp_breakdown()
    rows: list[dict[str, Any]] = []

    for q in CLINVAR_QUERIES:
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", f"{q['gene']}_{q['expected_token']}").strip("_")
        sres = http_json(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            f"cv_search_{slug}.json",
            params={"db": "clinvar", "term": q["search"], "retmode": "json", "retmax": 10},
            sleep_s=0.38,
        )
        ids = sres["esearchresult"].get("idlist") or []
        if not ids:
            raise RuntimeError(f"No ClinVar hit for {q['search']}")
        esum = http_json(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            f"cv_esum_{slug}.json",
            params={"db": "clinvar", "id": ",".join(ids[:6]), "retmode": "json"},
            sleep_s=0.38,
        )["result"]

        chosen = None
        for cid in ids[:6]:
            rec = esum.get(cid)
            if not isinstance(rec, dict):
                continue
            title = str(rec.get("title") or "")
            if q["expected_token"] in title:
                chosen = (cid, rec)
                break
        if chosen is None:
            raise RuntimeError(f"Exact token {q['expected_token']} not found in ClinVar esummary for {q['search']}")

        cid, rec = chosen
        title = str(rec.get("title") or "")
        accession = str(rec.get("accession") or "")
        germline = rec.get("germline_classification") or {}
        clnsig = str(germline.get("description") or "")
        review = str(germline.get("review_status") or "")
        traits = sorted(
            {
                str(t.get("trait_name") or "")
                for t in (germline.get("trait_set") or [])
                if t.get("trait_name") and str(t.get("trait_name")).lower() != "not provided"
            }
        )
        vset = (rec.get("variation_set") or [{}])[0]
        rsids = [
            f"rs{x['db_id']}"
            for x in (vset.get("variation_xrefs") or [])
            if x.get("db_source") == "dbSNP" and x.get("db_id")
        ]
        m = re.search(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})", q["expected_token"])
        assert m is not None
        ref_aa3, pos_str, alt_aa3 = m.group(1), m.group(2), m.group(3)
        pos = int(pos_str)
        ref_aa1 = AA3[ref_aa3]
        seq = uniprot_seqs[q["uniprot"]]
        uniprot_aa = seq[pos - 1] if 1 <= pos <= len(seq) else "?"
        residue_match = uniprot_aa == ref_aa1

        # Match UniProt domain overlapping precursor position
        sub_feat = uniprot_df[
            (uniprot_df["uniprot_accession"] == q["uniprot"])
            & (uniprot_df["feature_type"].isin(["Signal", "Propeptide", "Domain", "Transmembrane", "Topological domain"]))
        ]
        dom_hits = []
        for _, frow in sub_feat.iterrows():
            s_aa, e_aa = frow["start_aa"], frow["end_aa"]
            if pd.notna(s_aa) and pd.notna(e_aa) and int(s_aa) <= pos <= int(e_aa):
                desc = f"{frow['feature_type']}: {frow['description']}".strip(": ")
                dom_hits.append(desc)
        domain_str = "; ".join(dom_hits) if dom_hits else "Chain / mature region"

        rows.append(
            {
                "gene": q["gene"],
                "uniprot_accession": q["uniprot"],
                "clinvar_uid": cid,
                "clinvar_accession": accession,
                "clinvar_title": title,
                "protein_change_precursor": q["expected_token"],
                "precursor_pos": pos,
                "mature_pos_offset": q["mature_offset"],
                "legacy_mature_alias": q["legacy_mature_alias"],
                "uniprot_ref_aa": uniprot_aa,
                "clinvar_ref_aa": ref_aa1,
                "uniprot_residue_verified": residue_match,
                "uniprot_domain": domain_str,
                "rsid": rsids[0] if rsids else "",
                "germline_classification": clnsig,
                "review_status": review,
                "clinvar_traits": "; ".join(traits[:3]),
                "phenotype_context": q["phenotype_context"],
                "gene_clinvar_total": gene_counts[q["gene"]]["clinvar_total_records"],
                "gene_clinvar_plp_single_gene": gene_counts[q["gene"]]["clinvar_plp_single_gene_records"],
                "alb_plp_analbuminemia_count": alb_bd["alb_plp_analbuminemia"] if q["gene"] == "ALB" else 0,
                "alb_plp_snv_count": alb_bd["alb_plp_snv"] if q["gene"] == "ALB" else 0,
                "alb_plp_non_snv_count": alb_bd["alb_plp_non_snv"] if q["gene"] == "ALB" else 0,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "genomics_clinical_variants.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 3. Statistical Helpers for Transcriptomics
# ---------------------------------------------------------------------------

def hedges_g_ci(x_case: np.ndarray, x_ctrl: np.ndarray) -> dict[str, float]:
    x1 = np.asarray(x_case, dtype=float)
    x0 = np.asarray(x_ctrl, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    n1, n0 = len(x1), len(x0)
    if n1 < 2 or n0 < 2:
        return {k: float("nan") for k in ("effect_size", "ci_low", "ci_high", "mean_diff", "t_p", "np_p")}
    m1, m0 = float(np.mean(x1)), float(np.mean(x0))
    v1, v0 = float(np.var(x1, ddof=1)), float(np.var(x0, ddof=1))
    df_p = n1 + n0 - 2
    sp = math.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / df_p) if df_p > 0 else float("nan")
    j = 1.0 - 3.0 / (4.0 * df_p - 1.0) if df_p > 1 else 1.0
    d = (m1 - m0) / sp if sp > 0 else 0.0
    g = j * d
    se_g = math.sqrt((n1 + n0) / (n1 * n0) + (g * g) / (2.0 * (n1 + n0)))
    t_crit = float(stats.t.ppf(0.975, df=df_p)) if df_p > 0 else Z95
    t_p = float(stats.ttest_ind(x1, x0, equal_var=False).pvalue)
    np_p = float(stats.mannwhitneyu(x1, x0, alternative="two-sided").pvalue)
    return {
        "effect_size": g,
        "ci_low": g - t_crit * se_g,
        "ci_high": g + t_crit * se_g,
        "mean_diff": m1 - m0,
        "t_p": t_p,
        "np_p": np_p,
    }


def paired_cohens_dz_ci(x_post: np.ndarray, x_pre: np.ndarray) -> dict[str, float]:
    diff = np.asarray(x_post, dtype=float) - np.asarray(x_pre, dtype=float)
    diff = diff[np.isfinite(diff)]
    n = len(diff)
    if n < 3:
        return {k: float("nan") for k in ("effect_size", "ci_low", "ci_high", "mean_diff", "t_p", "np_p")}
    md = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    dz = md / sd if sd > 0 else 0.0
    se_dz = math.sqrt((1.0 / n) + (dz * dz) / (2.0 * n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    t_p = float(stats.ttest_rel(x_post, x_pre).pvalue)
    try:
        np_p = float(stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
    except ValueError:
        np_p = 1.0
    return {
        "effect_size": dz,
        "ci_low": dz - t_crit * se_dz,
        "ci_high": dz + t_crit * se_dz,
        "mean_diff": md,
        "t_p": t_p,
        "np_p": np_p,
    }


def apply_bh_fdr(df: pd.DataFrame, p_col: str = "p_value") -> pd.Series:
    pvals = df[p_col].to_numpy(dtype=float)
    qvals = np.full_like(pvals, np.nan)
    mask = np.isfinite(pvals)
    if mask.sum() > 0:
        _, q_valid, _, _ = multipletests(pvals[mask], method="fdr_bh")
        qvals[mask] = q_valid
    return pd.Series(qvals, index=df.index)


# ---------------------------------------------------------------------------
# 4. GEO Cohorts
# ---------------------------------------------------------------------------

def parse_series_matrix_metadata(gz_path: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    meta: dict[str, list[str]] = {}
    char_rows: list[list[str]] = []
    expr_lines: list[str] = []
    in_table = False
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.rstrip("\r\n")
            if s.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if s.startswith("!series_matrix_table_end"):
                in_table = False
                continue
            if in_table:
                expr_lines.append(s)
                continue
            if s.startswith("!Sample_characteristics_ch1\t"):
                parts = [p.strip().strip('"') for p in s.split("\t")[1:]]
                char_rows.append(parts)
            elif s.startswith("!Sample_"):
                parts = s.split("\t")
                key = parts[0]
                vals = [p.strip().strip('"') for p in parts[1:]]
                if key not in meta:
                    meta[key] = vals
    n_samples = len(meta.get("!Sample_geo_accession", []))
    records: list[dict[str, str]] = []
    for i in range(n_samples):
        rec = {
            "gsm": meta["!Sample_geo_accession"][i],
            "title": meta.get("!Sample_title", [""] * n_samples)[i],
            "source": meta.get("!Sample_source_name_ch1", [""] * n_samples)[i],
        }
        for ci, crow in enumerate(char_rows):
            val = crow[i] if i < len(crow) else ""
            if ":" in val:
                k, v = val.split(":", 1)
                k_clean = re.sub(r"[^a-z0-9]+", "_", k.strip().lower()).strip("_")
                rec[k_clean] = v.strip()
            else:
                rec[f"char_{ci}"] = val
        records.append(rec)
    meta_df = pd.DataFrame(records)
    expr_df = None
    if len(expr_lines) > 1:
        expr_df = pd.read_csv(io.StringIO("\n".join(expr_lines)), sep="\t", index_col=0, low_memory=False)
        expr_df.index = expr_df.index.astype(str).str.strip('"')
        expr_df.columns = [str(c).strip('"') for c in expr_df.columns]
    return meta_df, expr_df


def resolve_panel_ensembl_ids() -> dict[str, str]:
    """Map every gene in ALL_QUERY_GENES to its Ensembl gene ID via Open Targets v4."""
    return resolve_ot_genes(ALL_QUERY_GENES)


def analyze_gse327102(ensg_map: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    mat_gz = download_file(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE327nnn/GSE327102/matrix/GSE327102_series_matrix.txt.gz",
        GEO_CACHE / "GSE327102_series_matrix.txt.gz",
    )
    cnt_gz = download_file(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE327nnn/GSE327102/suppl/GSE327102_gene_counts_GEOv2.txt.gz",
        GEO_CACHE / "GSE327102_gene_counts_GEOv2.txt.gz",
    )
    meta_df, _ = parse_series_matrix_metadata(mat_gz)
    raw = pd.read_csv(cnt_gz, sep="\t", low_memory=False)
    sample_cols = [c for c in raw.columns if re.match(r"^MG\d+_(Pre|Post)$", str(c))]
    if len(sample_cols) != 20:
        raise RuntimeError(f"Expected 20 paired sample columns in GSE327102, got {sample_cols}")

    counts = raw[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    ensg_clean = raw["Geneid"].astype(str).str.replace(r"\.\d+$", "", regex=True)
    counts.index = ensg_clean
    # Collapse rare duplicate Ensembl IDs by sum
    counts = counts.groupby(level=0).sum()

    # 1. Primary normalization: library-size log2(CPM + 1)
    lib_sizes = counts.sum(axis=0)
    cpm = counts.div(lib_sizes, axis=1) * 1e6
    log2_cpm = np.log2(cpm + 1.0)

    # 2. Sensitivity normalization: DESeq2-style median-of-ratios size factors
    nonzero = counts[(counts > 0).all(axis=1)]
    geo_means = np.exp(np.log(nonzero).mean(axis=1))
    ratios = nonzero.div(geo_means, axis=0)
    size_factors = ratios.median(axis=0)
    deseq_norm = np.log2(counts.div(size_factors, axis=1) + 1.0)

    patients = sorted({c.split("_")[0] for c in sample_cols})
    pre_cols = [f"{p}_Pre" for p in patients]
    post_cols = [f"{p}_Post" for p in patients]
    assert len(patients) == 10 and all(c in log2_cpm.columns for c in pre_cols + post_cols)

    # Panel validation rows
    val_rows: list[dict[str, Any]] = []
    for gene in PANEL_GENES:
        ensg = ensg_map[gene]
        if ensg not in log2_cpm.index:
            continue
        x_pre = log2_cpm.loc[ensg, pre_cols].to_numpy(dtype=float)
        x_post = log2_cpm.loc[ensg, post_cols].to_numpy(dtype=float)
        st = paired_cohens_dz_ci(x_post, x_pre)
        # Sensitivity check with DESeq2 median-of-ratios
        st_deseq = paired_cohens_dz_ci(
            deseq_norm.loc[ensg, post_cols].to_numpy(dtype=float),
            deseq_norm.loc[ensg, pre_cols].to_numpy(dtype=float),
        )
        val_rows.append(
            {
                "cohort": "GSE327102",
                "contrast": "Post_vs_Pre_Efgartigimod_Blood",
                "design": "paired",
                "gene": gene,
                "module": PANEL_MODULES[gene],
                "n_case_or_pairs": len(patients),
                "n_control": len(patients),
                "mean_case": round(float(np.mean(x_post)), 4),
                "mean_control": round(float(np.mean(x_pre)), 4),
                "log2fc_or_diff": round(st["mean_diff"], 4),
                "effect_metric": "Cohens_dz",
                "effect_size": round(st["effect_size"], 4),
                "ci_low": round(st["ci_low"], 4),
                "ci_high": round(st["ci_high"], 4),
                "p_value": st["t_p"],
                "nonparam_p": st["np_p"],
                "sensitivity_deseq_dz": round(st_deseq["effect_size"], 4),
                "sensitivity_deseq_p": st_deseq["t_p"],
            }
        )
    df_val = pd.DataFrame(val_rows)
    df_val["fdr_q"] = apply_bh_fdr(df_val, "p_value")

    # Bulk-blood cell-composition audit rows
    cell_rows: list[dict[str, Any]] = []
    for gene, lineage in LINEAGE_MARKERS.items():
        ensg = ensg_map[gene]
        if ensg not in log2_cpm.index:
            continue
        x_pre = log2_cpm.loc[ensg, pre_cols].to_numpy(dtype=float)
        x_post = log2_cpm.loc[ensg, post_cols].to_numpy(dtype=float)
        st = paired_cohens_dz_ci(x_post, x_pre)
        cell_rows.append(
            {
                "cohort": "GSE327102",
                "gene": gene,
                "lineage": lineage,
                "n_pairs": len(patients),
                "mean_pre_log2cpm": round(float(np.mean(x_pre)), 4),
                "mean_post_log2cpm": round(float(np.mean(x_post)), 4),
                "paired_log2fc": round(st["mean_diff"], 4),
                "cohens_dz": round(st["effect_size"], 4),
                "ci_low": round(st["ci_low"], 4),
                "ci_high": round(st["ci_high"], 4),
                "paired_t_p": st["t_p"],
                "wilcoxon_p": st["np_p"],
            }
        )
    df_cell = pd.DataFrame(cell_rows)
    df_cell["fdr_q"] = apply_bh_fdr(df_cell, "paired_t_p")
    df_cell.to_csv(RESULTS / "geo_cell_composition_audit.csv", index=False)

    summary = {
        "cohort": "GSE327102",
        "pmid": "43107414",
        "tissue": "Peripheral whole blood",
        "platform": "Illumina NovaSeq 6000 RNA-seq (GPL24676)",
        "contrast": "Week-4 post- vs pre-efgartigimod (on stable background immunotherapies)",
        "raw_samples": len(meta_df),
        "unique_donors": len(patients),
        "n_case_or_pairs": len(patients),
        "n_control": len(patients),
        "dedup_note": "10 patient-matched Pre/Week-4 Post pairs on stable background immunotherapies (0 duplicates); exact t(df=9)=2.262 CIs & DESeq2 sensitivity",
        "genes_tested": len(df_val),
        "absent_panel_genes": "; ".join([g for g in PANEL_GENES if ensg_map[g] not in log2_cpm.index]) or "none",
        "nominal_p_lt_0_05": int((df_val["p_value"] < 0.05).sum()),
        "fdr_lt_0_05": int((df_val["fdr_q"] < 0.05).sum()),
    }
    return df_val, df_cell, summary


def analyze_gse85452() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    mat_gz = download_file(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE85nnn/GSE85452/matrix/GSE85452_series_matrix.txt.gz",
        GEO_CACHE / "GSE85452_series_matrix.txt.gz",
    )
    loess_gz = download_file(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE85nnn/GSE85452/suppl/GSE85452_Loess_normalized_data_with_annotation.txt.gz",
        GEO_CACHE / "GSE85452_Loess_normalized_data_with_annotation.txt.gz",
    )
    meta_df, _ = parse_series_matrix_metadata(mat_gz)
    loess = pd.read_csv(loess_gz, sep="\t", low_memory=False)
    sample_cols = [c for c in loess.columns if c.endswith(" loess normalized")]

    # Map title -> loess column (C_MG_108_CD14 2 -> C_MG_108_CD14_2 loess normalized)
    meta_df["loess_col"] = meta_df["title"].str.replace(" ", "_", regex=False) + " loess normalized"
    missing_cols = [c for c in meta_df["loess_col"] if c not in sample_cols]
    if missing_cols:
        raise RuntimeError(f"Unmatched GSE85452 loess columns: {missing_cols}")

    # Normalize donor ID to collapse BOTH technical repeats annotated in Sample_source_name_ch1:
    #   - GSM2267281 ("C_MG_108_CD14 2" -> "Repeat of C_MG_108_CD14")
    #   - GSM2267285 ("F49O_CD14"       -> "Repeat of F49CD14")
    def _resolve_donor_id(row: pd.Series) -> str:
        src = str(row.get("source") or "").strip()
        m_rep = re.match(r"^Repeat\s+of\s+(.+)$", src, flags=re.I)
        if m_rep:
            return m_rep.group(1).strip()
        return re.sub(r"\s+2$", "", str(row["title"]).strip())

    meta_df["donor_id"] = meta_df.apply(_resolve_donor_id, axis=1)
    pheno_col = next(c for c in meta_df.columns if "phenotype" in c)
    meta_df["group"] = meta_df[pheno_col].str.strip()
    twin_col = next(c for c in meta_df.columns if "twin" in c)
    meta_df["twin_norm"] = meta_df[twin_col].str.strip().str.lower().str.replace("piar", "pair", regex=False)

    # Deduplicate to donor level (mean of technical replicates) and map legacy IL8 -> CXCL8
    expr_num = loess[meta_df["loess_col"].tolist()].apply(pd.to_numeric, errors="coerce")
    expr_num["ILMN_GENE"] = loess["ILMN_GENE"].astype(str).str.strip().str.upper().replace({"IL8": "CXCL8"})

    # Keep highest-variance probe per gene symbol
    probe_var = expr_num.drop(columns=["ILMN_GENE"]).var(axis=1)
    expr_num["_var"] = probe_var
    gene_expr = expr_num.sort_values("_var", ascending=False).drop_duplicates("ILMN_GENE").set_index("ILMN_GENE").drop(columns=["_var"])

    # Collapse technical replicates to unique donors
    donor_expr_dict: dict[str, pd.Series] = {}
    donor_group: dict[str, str] = {}
    donor_twin: dict[str, str] = {}
    for donor, grp in meta_df.groupby("donor_id", sort=True):
        cols = grp["loess_col"].tolist()
        donor_expr_dict[str(donor)] = gene_expr[cols].mean(axis=1)
        donor_group[str(donor)] = str(grp["group"].iloc[0])
        # Keep non-singleton twin label if present across replicates
        tvals = [t for t in grp["twin_norm"].tolist() if "twin" in t]
        donor_twin[str(donor)] = tvals[0] if tvals else "singleton"
    donor_df = pd.DataFrame(donor_expr_dict)

    mg_donors = [d for d, g in donor_group.items() if g == "MG"]
    hc_donors = [d for d, g in donor_group.items() if g == "Healthy"]
    # Also compute singleton-only sensitivity (3 MG vs 9 Healthy) and discordant MZ twin pairs (17, 19, 22)
    sing_mg = [d for d in mg_donors if donor_twin[d] == "singleton"]
    sing_hc = [d for d in hc_donors if donor_twin[d] == "singleton"]

    rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    for gene in PANEL_GENES:
        if gene not in donor_df.index:
            continue
        x_mg = donor_df.loc[gene, mg_donors].to_numpy(dtype=float)
        x_hc = donor_df.loc[gene, hc_donors].to_numpy(dtype=float)
        st = hedges_g_ci(x_mg, x_hc)
        st_sing = hedges_g_ci(
            donor_df.loc[gene, sing_mg].to_numpy(dtype=float),
            donor_df.loc[gene, sing_hc].to_numpy(dtype=float),
        )
        # Discordant twin pairs (17, 19, 22)
        dt_diffs = []
        for tp in ["twin pair 17", "twin pair 19", "twin pair 22"]:
            t_mg = [d for d in mg_donors if donor_twin[d] == tp]
            t_hc = [d for d in hc_donors if donor_twin[d] == tp]
            if len(t_mg) == 1 and len(t_hc) == 1:
                dt_diffs.append(float(donor_df.loc[gene, t_mg[0]] - donor_df.loc[gene, t_hc[0]]))
        rows.append(
            {
                "cohort": "GSE85452",
                "contrast": "MG_vs_Healthy_CD14_Monocytes",
                "design": "unpaired_deduplicated",
                "gene": gene,
                "module": PANEL_MODULES[gene],
                "n_case_or_pairs": len(mg_donors),
                "n_control": len(hc_donors),
                "mean_case": round(float(np.mean(x_mg)), 4),
                "mean_control": round(float(np.mean(x_hc)), 4),
                "log2fc_or_diff": round(st["mean_diff"], 4),
                "effect_metric": "Hedges_g",
                "effect_size": round(st["effect_size"], 4),
                "ci_low": round(st["ci_low"], 4),
                "ci_high": round(st["ci_high"], 4),
                "p_value": st["t_p"],
                "nonparam_p": st["np_p"],
                "sensitivity_deseq_dz": float("nan"),
                "sensitivity_deseq_p": float("nan"),
            }
        )
        sens_rows.append(
            {
                "cohort": "GSE85452",
                "gene": gene,
                "all_donors_hedges_g": round(st["effect_size"], 4),
                "all_donors_p": st["t_p"],
                "singleton_hedges_g": round(st_sing["effect_size"], 4),
                "singleton_p": st_sing["t_p"],
                "discordant_mz_twin_mean_diff": round(float(np.mean(dt_diffs)), 4) if dt_diffs else float("nan"),
                "discordant_mz_pairs": len(dt_diffs),
            }
        )
    df_val = pd.DataFrame(rows)
    df_val["fdr_q"] = apply_bh_fdr(df_val, "p_value")
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(RESULTS / "geo_gse85452_twin_sensitivity.csv", index=False)

    absent_854 = [g for g in PANEL_GENES if g not in donor_df.index]
    summary = {
        "cohort": "GSE85452",
        "pmid": "28549776",
        "tissue": "Purified CD14+ blood monocytes",
        "platform": "Illumina HumanHT-12 v4.0 (GPL10558)",
        "contrast": "MG vs Healthy CD14+ monocytes",
        "raw_samples": len(meta_df),
        "unique_donors": len(donor_df.columns),
        "n_case_or_pairs": len(mg_donors),
        "n_control": len(hc_donors),
        "dedup_note": "Collapsed C_MG_108_CD14 2 & F49O_CD14 repeats (25→23 unique donors; IL8→CXCL8); 6 MZ-twin pairs audited via singleton & discordant-twin sensitivities",
        "genes_tested": len(df_val),
        "absent_panel_genes": "; ".join(absent_854) if absent_854 else "none",
        "nominal_p_lt_0_05": int((df_val["p_value"] < 0.05).sum()),
        "fdr_lt_0_05": int((df_val["fdr_q"] < 0.05).sum()),
    }
    return df_val, df_sens, summary


def parse_soft_platform_gene_map(soft_gz: Path, target_genes: set[str]) -> dict[str, str]:
    """Extract probe_id -> HGNC gene symbol from a GEO family.soft.gz platform table."""
    probe_to_gene: dict[str, str] = {}
    in_plat = False
    header: list[str] | None = None
    id_idx = 0
    sym_cols: list[int] = []
    with gzip.open(soft_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!platform_table_begin"):
                in_plat = True
                header = None
                continue
            if line.startswith("!platform_table_end"):
                break
            if not in_plat:
                continue
            parts = line.rstrip("\r\n").split("\t")
            if header is None:
                header = [h.strip() for h in parts]
                low_h = [h.lower() for h in header]
                id_idx = low_h.index("id") if "id" in low_h else 0
                tt_idx = low_h.index("transcript_type") if "transcript_type" in low_h else -1
                for idx, lh in enumerate(low_h):
                    if any(k in lh for k in ("gene_assignment", "gene_symbol", "genesymbol", "symbol", "mrna_assignment")) or lh == "orf":
                        sym_cols.append(idx)
                continue
            if len(parts) <= id_idx:
                continue
            if tt_idx >= 0 and tt_idx < len(parts) and "lncrna" in parts[tt_idx].strip().lower():
                continue
            pid = parts[id_idx].strip()
            for sc in sym_cols:
                if sc >= len(parts):
                    continue
                val = parts[sc].strip()
                if not val or val == "---":
                    continue
                # Direct symbol match (GPL26963)
                up_val = val.upper()
                if up_val in target_genes:
                    probe_to_gene[pid] = up_val
                    break
                # Affymetrix gene_assignment format: "NM_004107 // FCGRT // Fc fragment..."
                if "//" in val:
                    for entry in val.split("///"):
                        segs = [s.strip() for s in entry.split("//")]
                        if len(segs) >= 2 and segs[1].upper() in target_genes:
                            probe_to_gene[pid] = segs[1].upper()
                            break
                    if pid in probe_to_gene:
                        break
    return probe_to_gene


def analyze_gse103974() -> tuple[pd.DataFrame, dict[str, Any]]:
    mat_gz = download_file(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE103nnn/GSE103974/matrix/GSE103974_series_matrix.txt.gz",
        GEO_CACHE / "GSE103974_series_matrix.txt.gz",
    )
    soft_gz = download_file(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE103nnn/GSE103974/soft/GSE103974_family.soft.gz",
        GEO_CACHE / "GSE103974_family.soft.gz",
    )
    meta_df, expr_df = parse_series_matrix_metadata(mat_gz)
    assert expr_df is not None
    p2g = parse_soft_platform_gene_map(soft_gz, set(PANEL_GENES))

    # Map probes -> gene symbol (highest variance probe per gene)
    sub = expr_df.loc[expr_df.index.intersection(list(p2g.keys()))].apply(pd.to_numeric, errors="coerce")
    sub["GENE"] = [p2g[idx] for idx in sub.index]
    sub["_var"] = sub.drop(columns=["GENE"]).var(axis=1)
    gene_df = sub.sort_values("_var", ascending=False).drop_duplicates("GENE").set_index("GENE").drop(columns=["_var"])

    gc_pos = meta_df.loc[meta_df["morphology"].str.contains("^Germinal Center$", case=False, na=False), "gsm"].tolist()
    gc_neg = meta_df.loc[meta_df["morphology"].str.contains("No Germinal Center", case=False, na=False), "gsm"].tolist()
    if len(gc_pos) < 3 or len(gc_neg) < 3:
        raise RuntimeError(f"Unexpected GSE103974 morphology counts: pos={len(gc_pos)}, neg={len(gc_neg)}")

    rows: list[dict[str, Any]] = []
    for gene in PANEL_GENES:
        if gene not in gene_df.index:
            continue
        x1 = gene_df.loc[gene, gc_pos].to_numpy(dtype=float)
        x0 = gene_df.loc[gene, gc_neg].to_numpy(dtype=float)
        st = hedges_g_ci(x1, x0)
        rows.append(
            {
                "cohort": "GSE103974",
                "contrast": "MG_Thymus_GCpos_vs_GCneg",
                "design": "unpaired_unique_patients",
                "gene": gene,
                "module": PANEL_MODULES[gene],
                "n_case_or_pairs": len(gc_pos),
                "n_control": len(gc_neg),
                "mean_case": round(float(np.mean(x1)), 4),
                "mean_control": round(float(np.mean(x0)), 4),
                "log2fc_or_diff": round(st["mean_diff"], 4),
                "effect_metric": "Hedges_g",
                "effect_size": round(st["effect_size"], 4),
                "ci_low": round(st["ci_low"], 4),
                "ci_high": round(st["ci_high"], 4),
                "p_value": st["t_p"],
                "nonparam_p": st["np_p"],
                "sensitivity_deseq_dz": float("nan"),
                "sensitivity_deseq_p": float("nan"),
            }
        )
    df_val = pd.DataFrame(rows)
    df_val["fdr_q"] = apply_bh_fdr(df_val, "p_value")
    summary = {
        "cohort": "GSE103974",
        "pmid": "30308012",
        "tissue": "MG thymus (thymectomy)",
        "platform": "Affymetrix HTA 2.0 (GPL17586)",
        "contrast": "Germinal Center Grade 1-4 vs Grade 0 MG thymus",
        "raw_samples": len(meta_df),
        "unique_donors": len(meta_df),
        "n_case_or_pairs": len(gc_pos),
        "n_control": len(gc_neg),
        "dedup_note": "13 unique MG thymectomy donors (7 GC+ vs 6 GC−); highest-variance probe per HGNC symbol",
        "genes_tested": len(df_val),
        "absent_panel_genes": "; ".join([g for g in PANEL_GENES if g not in gene_df.index]) or "none",
        "nominal_p_lt_0_05": int((df_val["p_value"] < 0.05).sum()),
        "fdr_lt_0_05": int((df_val["fdr_q"] < 0.05).sum()),
    }
    return df_val, summary


def analyze_gse263220() -> tuple[pd.DataFrame, dict[str, Any]]:
    mat_gz = download_file(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE263nnn/GSE263220/matrix/GSE263220_series_matrix.txt.gz",
        GEO_CACHE / "GSE263220_series_matrix.txt.gz",
    )
    soft_gz = download_file(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE263nnn/GSE263220/soft/GSE263220_family.soft.gz",
        GEO_CACHE / "GSE263220_family.soft.gz",
    )
    meta_df, expr_df = parse_series_matrix_metadata(mat_gz)
    assert expr_df is not None
    p2g = parse_soft_platform_gene_map(soft_gz, set(PANEL_GENES))

    sub = expr_df.loc[expr_df.index.intersection(list(p2g.keys()))].apply(pd.to_numeric, errors="coerce")
    sub["GENE"] = [p2g[idx] for idx in sub.index]
    sub["_var"] = sub.drop(columns=["GENE"]).var(axis=1)
    gene_df = sub.sort_values("_var", ascending=False).drop_duplicates("GENE").set_index("GENE").drop(columns=["_var"])

    mg_ids = meta_df.loc[meta_df["condition"].str.contains("myasthenia", case=False, na=False), "gsm"].tolist()
    hc_ids = meta_df.loc[meta_df["condition"].str.contains("normal", case=False, na=False), "gsm"].tolist()
    if len(mg_ids) != 8 or len(hc_ids) != 8:
        raise RuntimeError(f"Unexpected GSE263220 group counts: MG={len(mg_ids)}, HC={len(hc_ids)}")

    rows: list[dict[str, Any]] = []
    for gene in PANEL_GENES:
        if gene not in gene_df.index:
            continue
        x1 = gene_df.loc[gene, mg_ids].to_numpy(dtype=float)
        x0 = gene_df.loc[gene, hc_ids].to_numpy(dtype=float)
        st = hedges_g_ci(x1, x0)
        rows.append(
            {
                "cohort": "GSE263220",
                "contrast": "MG_vs_Healthy_PBMCs",
                "design": "unpaired_unique_patients",
                "gene": gene,
                "module": PANEL_MODULES[gene],
                "n_case_or_pairs": len(mg_ids),
                "n_control": len(hc_ids),
                "mean_case": round(float(np.mean(x1)), 4),
                "mean_control": round(float(np.mean(x0)), 4),
                "log2fc_or_diff": round(st["mean_diff"], 4),
                "effect_metric": "Hedges_g",
                "effect_size": round(st["effect_size"], 4),
                "ci_low": round(st["ci_low"], 4),
                "ci_high": round(st["ci_high"], 4),
                "p_value": st["t_p"],
                "nonparam_p": st["np_p"],
                "sensitivity_deseq_dz": float("nan"),
                "sensitivity_deseq_p": float("nan"),
            }
        )
    df_val = pd.DataFrame(rows)
    df_val["fdr_q"] = apply_bh_fdr(df_val, "p_value")
    summary = {
        "cohort": "GSE263220",
        "pmid": "39113081",
        "tissue": "Peripheral blood mononuclear cells (PBMCs)",
        "platform": "Arraystar Human LncRNA/mRNA v5 (GPL26963)",
        "contrast": "MG vs Healthy PBMCs",
        "raw_samples": len(meta_df),
        "unique_donors": len(meta_df),
        "n_case_or_pairs": len(mg_ids),
        "n_control": len(hc_ids),
        "dedup_note": "16 unique age/sex-balanced PBMC donors (8 MG vs 8 Healthy); protein-coding probes mapped from GPL26963",
        "genes_tested": len(df_val),
        "absent_panel_genes": "; ".join([g for g in PANEL_GENES if g not in gene_df.index]) or "none",
        "nominal_p_lt_0_05": int((df_val["p_value"] < 0.05).sum()),
        "fdr_lt_0_05": int((df_val["fdr_q"] < 0.05).sum()),
    }
    return df_val, summary


def main() -> None:
    print("1. Resolving Open Targets genes & diseases...", flush=True)
    all_ensg = resolve_panel_ensembl_ids()
    diseases = resolve_ot_diseases()
    df_assoc, df_const = fetch_opentargets(all_ensg, diseases)
    print(f"   Saved genomics_opentargets.csv ({len(df_assoc)} rows) & genomics_target_constraint.csv ({len(df_const)} rows)")

    print("2. Fetching UniProtKB domain features & ClinVar reconciliation...", flush=True)
    df_up, up_seqs = fetch_uniprot_features()
    df_cv = fetch_clinvar_reconciliation(up_seqs, df_up)
    print(f"   Saved uniprot_domain_features.csv ({len(df_up)} rows) & genomics_clinical_variants.csv ({len(df_cv)} rows)")
    if not df_cv["uniprot_residue_verified"].all():
        bad = df_cv[~df_cv["uniprot_residue_verified"]][["gene", "protein_change_precursor", "uniprot_ref_aa", "clinvar_ref_aa"]]
        raise RuntimeError(f"ClinVar-to-UniProt residue mismatch:\n{bad}")

    print("3. Reprocessing 4 human MG GEO cohorts...", flush=True)
    df_327, df_cell, sum_327 = analyze_gse327102(all_ensg)
    df_854, df_twin, sum_854 = analyze_gse85452()
    df_103, sum_103 = analyze_gse103974()
    df_263, sum_263 = analyze_gse263220()

    df_all_geo = pd.concat([df_327, df_854, df_103, df_263], ignore_index=True)
    df_all_geo.to_csv(RESULTS / "geo_fcrn_myeloid_validation.csv", index=False)

    df_sum = pd.DataFrame([sum_327, sum_854, sum_103, sum_263])
    df_sum.to_csv(RESULTS / "geo_cohort_summary.csv", index=False)

    print("\n=== GEO COHORT SUMMARY ===")
    print(df_sum[["cohort", "unique_donors", "n_case_or_pairs", "n_control", "genes_tested", "nominal_p_lt_0_05", "fdr_lt_0_05"]].to_string(index=False))
    print("\n=== TOP GSE327102 PAIRED EFGARTIGIMOD SHIFTS ===")
    print(df_327.sort_values("p_value").head(12)[["gene", "module", "log2fc_or_diff", "effect_size", "ci_low", "ci_high", "p_value", "fdr_q"]].to_string(index=False))
    print("\n=== TOP GSE103974 MG THYMUS GC+ vs GC- ===")
    print(df_103.sort_values("p_value").head(10)[["gene", "module", "effect_size", "p_value", "fdr_q"]].to_string(index=False))
    print("\n=== TOP GSE85452 MG MONOCYTES ===")
    print(df_854.sort_values("p_value").head(8)[["gene", "module", "effect_size", "p_value", "fdr_q"]].to_string(index=False))
    print("\n=== TOP GSE263220 MG PBMCs ===")
    print(df_263.sort_values("p_value").head(8)[["gene", "module", "effect_size", "p_value", "fdr_q"]].to_string(index=False))
    print("\n=== CLINVAR RECONCILIATION ===")
    print(df_cv[["gene", "clinvar_accession", "protein_change_precursor", "uniprot_residue_verified", "germline_classification", "gene_clinvar_plp_single_gene"]].to_string(index=False))


if __name__ == "__main__":
    main()
