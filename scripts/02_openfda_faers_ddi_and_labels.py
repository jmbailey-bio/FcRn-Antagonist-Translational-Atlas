#!/usr/bin/env python3
"""Shared statistical engine, OpenFDA error-handling client, MedDRA endpoint
definitions, indication-restricted DDI scenarios, and FDA label parsers for
FcRn antagonists vs Complement C5 inhibitors in Myasthenia Gravis and CIDP.

OpenFDA JSON policy:
  - HTTP 404 with error.code == "NOT_FOUND" and "No matches found" -> 0
  - Any other HTTP/API error (ENDPOINT_NOT_FOUND, 429 after retries, missing
    meta.results.total) -> raise RuntimeError (never coerced to 0).

All zero-cell 2x2 odds ratios use exact conditional MLE / exact mid-p/Clopper-
style conditional bounds via scipy.stats.contingency.odds_ratio(kind="conditional")
rather than inflated Haldane-Anscombe point estimates on zero-event cells.
"""

from __future__ import annotations

import datetime as dt
import math
import re
import time
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats
from scipy.stats.contingency import odds_ratio as scipy_odds_ratio
from statsmodels.stats.multitest import multipletests

USER_AGENT = "FcRn-Antagonist-Translational-Atlas/1.0 (academic)"

# Drug matching tokens (case-insensitive substring match on FAERS drugname + prod_ai)
DRUGS: dict[str, tuple[str, ...]] = {
    "EFGARTIGIMOD": ("EFGARTIGIMOD", "VYVGART", "HYTRULO", "ARGX-113"),
    "ROZANOLIXIZUMAB": ("ROZANOLIXIZUMAB", "RYSTIGGO", "UCB7665"),
    "NIPOCALIMAB": ("NIPOCALIMAB", "IMAAVY", "M281", "JNJ-80202135"),
    "RAVULIZUMAB": ("RAVULIZUMAB", "ULTOMIRIS", "ALXN1210"),
    "ECULIZUMAB": ("ECULIZUMAB", "SOLIRIS", "BKEMV", "EPYSQLI"),
    "ZILUCOPLAN": ("ZILUCOPLAN", "ZILBRYSQ", "RA101495"),
}

CLASS_MEMBERS: dict[str, tuple[str, ...]] = {
    "FCRN_CLASS": ("EFGARTIGIMOD", "ROZANOLIXIZUMAB", "NIPOCALIMAB"),
    "C5_CLASS": ("RAVULIZUMAB", "ECULIZUMAB", "ZILUCOPLAN"),
}

# Exact normalized MedDRA Preferred Terms for MG and CIDP indications
MG_INDICATIONS: set[str] = {
    "MYASTHENIA GRAVIS",
    "GENERALIZED MYASTHENIA GRAVIS",
    "GENERALISED MYASTHENIA GRAVIS",
    "MYASTHENIA GRAVIS CRISIS",
    "OCULAR MYASTHENIA",
    "MYASTHENIA GRAVIS OCULAR",
}

CIDP_INDICATIONS: set[str] = {
    "CHRONIC INFLAMMATORY DEMYELINATING POLYRADICULONEUROPATHY",
    "CHRONIC INFLAMMATORY DEMYELINATING POLYNEUROPATHY",
}

# Pre-specified safety endpoints: strictly separate pure MedDRA PTs vs composite clusters vs outcome flags
ENDPOINTS: list[dict[str, Any]] = [
    {
        "endpoint_id": "aseptic_meningitis_pt",
        "label": "Aseptic meningitis (pure PT)",
        "kind": "pure_pt",
        "mode": "pt_set",
        "pts": {"MENINGITIS ASEPTIC"},
        "domain": "Neurological / CNS",
    },
    {
        "endpoint_id": "meningitis_any_comp",
        "label": "Meningitis / meningism (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "MENINGITIS ASEPTIC",
            "MENINGITIS",
            "MENINGITIS VIRAL",
            "MENINGITIS BACTERIAL",
            "MENINGITIS MENINGOCOCCAL",
            "MENINGISM",
        },
        "domain": "Neurological / CNS",
    },
    {
        "endpoint_id": "headache_pt",
        "label": "Headache (pure PT)",
        "kind": "pure_pt",
        "mode": "pt_set",
        "pts": {"HEADACHE"},
        "domain": "Neurological / CNS",
    },
    {
        "endpoint_id": "headache_migraine_comp",
        "label": "Headache / migraine (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "HEADACHE",
            "MIGRAINE",
            "TENSION HEADACHE",
            "SINUS HEADACHE",
            "CLUSTER HEADACHE",
            "VASCULAR HEADACHE",
            "MIGRAINE WITH AURA",
            "MIGRAINE WITHOUT AURA",
        },
        "domain": "Neurological / CNS",
    },
    {
        "endpoint_id": "hypoalbuminaemia_comp",
        "label": "Hypoalbuminaemia / blood albumin decreased",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {"HYPOALBUMINAEMIA", "BLOOD ALBUMIN DECREASED"},
        "domain": "Albumin / Lipid",
    },
    {
        "endpoint_id": "lipid_cholesterol_comp",
        "label": "Hypercholesterolaemia / dyslipidaemia (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "HYPERCHOLESTEROLAEMIA",
            "BLOOD CHOLESTEROL INCREASED",
            "HYPERLIPIDAEMIA",
            "DYSLIPIDAEMIA",
            "LOW DENSITY LIPOPROTEIN INCREASED",
            "BLOOD TRIGLYCERIDES INCREASED",
            "HYPERTRIGLYCERIDAEMIA",
        },
        "domain": "Albumin / Lipid",
    },
    {
        "endpoint_id": "hypogammaglobulinaemia_comp",
        "label": "Hypogammaglobulinaemia / IgG decreased",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "HYPOGAMMAGLOBULINAEMIA",
            "BLOOD IMMUNOGLOBULIN G DECREASED",
            "IMMUNOGLOBULINS DECREASED",
        },
        "domain": "Infections / Humoral",
    },
    {
        "endpoint_id": "urinary_tract_infection_pt",
        "label": "Urinary tract infection (pure PT)",
        "kind": "pure_pt",
        "mode": "pt_set",
        "pts": {"URINARY TRACT INFECTION"},
        "domain": "Infections / Humoral",
    },
    {
        "endpoint_id": "pneumonia_pt",
        "label": "Pneumonia (pure PT)",
        "kind": "pure_pt",
        "mode": "pt_set",
        "pts": {"PNEUMONIA"},
        "domain": "Infections / Humoral",
    },
    {
        "endpoint_id": "respiratory_infection_comp",
        "label": "Respiratory tract infection (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "PNEUMONIA",
            "UPPER RESPIRATORY TRACT INFECTION",
            "LOWER RESPIRATORY TRACT INFECTION",
            "NASOPHARYNGITIS",
            "BRONCHITIS",
            "COVID-19",
            "INFLUENZA",
            "SINUSITIS",
            "RESPIRATORY TRACT INFECTION",
            "PNEUMONIA BACTERIAL",
            "PNEUMONIA ASPIRATION",
        },
        "domain": "Infections / Humoral",
    },
    {
        "endpoint_id": "herpes_zoster_comp",
        "label": "Herpes zoster / simplex (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "HERPES ZOSTER",
            "ORAL HERPES",
            "HERPES SIMPLEX",
            "HERPES VIRUS INFECTION",
            "OPHTHALMIC HERPES ZOSTER",
            "HERPES ZOSTER DISSEMINATED",
        },
        "domain": "Infections / Humoral",
    },
    {
        "endpoint_id": "meningococcal_encapsulated_comp",
        "label": "Meningococcal / encapsulated bacterial infection (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "MENINGOCOCCAL INFECTION",
            "MENINGOCOCCAL SEPSIS",
            "MENINGOCOCCAL BACTERAEMIA",
            "MENINGITIS MENINGOCOCCAL",
            "NEISSERIA INFECTION",
            "NEISSERIA TEST POSITIVE",
            "GONOCOCCAL INFECTION",
            "HAEMOPHILUS INFECTION",
            "PNEUMOCOCCAL SEPSIS",
            "PNEUMONIA PNEUMOCOCCAL",
            "STREPTOCOCCAL SEPSIS",
        },
        "domain": "Infections / Humoral",
    },
    {
        "endpoint_id": "sepsis_opportunistic_comp",
        "label": "Sepsis / bacteraemia / opportunistic infection (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "SEPSIS",
            "SEPTIC SHOCK",
            "UROSEPSIS",
            "BACTERAEMIA",
            "FUNGAL INFECTION",
            "CANDIDIASIS",
            "ORAL CANDIDIASIS",
            "OPPORTUNISTIC INFECTION",
            "ASPERGILLOSIS",
            "PNEUMOCYSTIS JIROVECII PNEUMONIA",
        },
        "domain": "Infections / Humoral",
    },
    {
        "endpoint_id": "hypersensitivity_comp",
        "label": "Hypersensitivity / anaphylaxis / angioedema (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "HYPERSENSITIVITY",
            "ANAPHYLACTIC REACTION",
            "ANAPHYLACTIC SHOCK",
            "ANGIOEDEMA",
            "DRUG HYPERSENSITIVITY",
            "URTICARIA",
            "RASH",
            "PRURITUS",
        },
        "domain": "Immunogenicity / Admin",
    },
    {
        "endpoint_id": "injection_infusion_comp",
        "label": "Infusion / injection-site reaction (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "INFUSION RELATED REACTION",
            "INJECTION SITE REACTION",
            "INJECTION SITE PAIN",
            "INJECTION SITE ERYTHEMA",
            "INJECTION SITE SWELLING",
            "INJECTION SITE PRURITUS",
            "INJECTION SITE BRUISING",
            "INJECTION SITE RASH",
            "INJECTION SITE INDURATION",
        },
        "domain": "Immunogenicity / Admin",
    },
    {
        "endpoint_id": "mg_crisis_worsening_comp",
        "label": "MG crisis / worsening / bulbar-respiratory flare (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "MYASTHENIA GRAVIS CRISIS",
            "MYASTHENIA GRAVIS",
            "CONDITION AGGRAVATED",
            "DISEASE PROGRESSION",
            "MUSCULAR WEAKNESS",
            "DYSPHAGIA",
            "DYSPNOEA",
            "RESPIRATORY FAILURE",
        },
        "domain": "Disease Activity / Outcome",
    },
    {
        "endpoint_id": "fatal_outcome_death",
        "label": "All-cause fatal outcome (seriousnessdeath=1)",
        "kind": "outcome_flag",
        "mode": "death_flag",
        "pts": set(),
        "domain": "Disease Activity / Outcome",
    },
]
ENDPOINT_BY_ID = {ep["endpoint_id"]: ep for ep in ENDPOINTS}

# Co-therapy DDI scenarios (indication-restricted MG, 2024Q3-2026Q3) + 2 explicit negative controls
DDI_SCENARIOS: list[dict[str, Any]] = [
    {
        "ddi_id": "DDI_EFG_STEROID_RESP",
        "index_drug": "EFGARTIGIMOD",
        "codrug_label": "Systemic corticosteroids",
        "codrug_generics": ("PREDNISONE", "PREDNISOLONE", "METHYLPREDNISOLONE", "DEXAMETHASONE"),
        "event_id": "respiratory_infection_comp",
        "negative_control": False,
        "label_anchor": "VYVGART Sec 5.1 Infections (concomitant immunosuppressive steroids)",
        "window": ("20240701", "MG"),
    },
    {
        "ddi_id": "DDI_EFG_IMMUNOSUPP_SEPSIS",
        "index_drug": "EFGARTIGIMOD",
        "codrug_label": "Oral immunosuppressants (AZA/MMF/TAC/CsA)",
        "codrug_generics": ("AZATHIOPRINE", "MYCOPHENOLATE", "TACROLIMUS", "CYCLOSPORINE", "CICLOSPORIN", "METHOTREXATE"),
        "event_id": "sepsis_opportunistic_comp",
        "negative_control": False,
        "label_anchor": "VYVGART Sec 5.1 Infections (additive humoral + cellular immunosuppression)",
        "window": ("20240701", "MG"),
    },
    {
        "ddi_id": "DDI_EFG_PYRIDO_CRISIS",
        "index_drug": "EFGARTIGIMOD",
        "codrug_label": "Pyridostigmine",
        "codrug_generics": ("PYRIDOSTIGMINE", "MESTINON"),
        "event_id": "mg_crisis_worsening_comp",
        "negative_control": False,
        "label_anchor": "Standard-of-care cholinesterase co-therapy (channeling / disease severity audit)",
        "window": ("20240701", "MG"),
    },
    {
        "ddi_id": "DDI_EFG_IVIG_CRISIS",
        "index_drug": "EFGARTIGIMOD",
        "codrug_label": "IVIg / IgG rescue therapy",
        "codrug_generics": (
            "IMMUNOGLOBULIN",
            "IVIG",
            "GAMUNEX",
            "PRIVIGEN",
            "GAMMAGARD",
            "OCTAGAM",
            "PANZYGA",
            "HIZENTRA",
            "HYQVIA",
            "FLEBOGAMMA",
        ),
        "event_id": "mg_crisis_worsening_comp",
        "negative_control": False,
        "label_anchor": "VYVGART Sec 7.1 FcRn blockade accelerates clearance of IgG-containing products (IVIg/mAbs)",
        "window": ("20240701", "MG"),
    },
    {
        "ddi_id": "DDI_ROZ_STEROID_HEADACHE",
        "index_drug": "ROZANOLIXIZUMAB",
        "codrug_label": "Systemic corticosteroids",
        "codrug_generics": ("PREDNISONE", "PREDNISOLONE", "METHYLPREDNISOLONE", "DEXAMETHASONE"),
        "event_id": "headache_migraine_comp",
        "negative_control": False,
        "label_anchor": "RYSTIGGO Sec 5.2 Aseptic meningitis / severe headache co-therapy audit",
        "window": ("20240701", "MG"),
    },
    {
        "ddi_id": "DDI_ROZ_IMMUNOSUPP_RESP",
        "index_drug": "ROZANOLIXIZUMAB",
        "codrug_label": "Oral immunosuppressants (AZA/MMF/TAC/CsA)",
        "codrug_generics": ("AZATHIOPRINE", "MYCOPHENOLATE", "TACROLIMUS", "CYCLOSPORINE", "CICLOSPORIN", "METHOTREXATE"),
        "event_id": "respiratory_infection_comp",
        "negative_control": False,
        "label_anchor": "RYSTIGGO Sec 5.1 Infections",
        "window": ("20240701", "MG"),
    },
    {
        "ddi_id": "DDI_RAV_STEROID_RESP",
        "index_drug": "RAVULIZUMAB",
        "codrug_label": "Systemic corticosteroids",
        "codrug_generics": ("PREDNISONE", "PREDNISOLONE", "METHYLPREDNISOLONE", "DEXAMETHASONE"),
        "event_id": "respiratory_infection_comp",
        "negative_control": False,
        "label_anchor": "ULTOMIRIS Boxed Warning / Sec 5.1–5.2 Serious infections",
        "window": ("20240701", "MG"),
    },
    {
        "ddi_id": "DDI_RAV_IMMUNOSUPP_SEPSIS",
        "index_drug": "RAVULIZUMAB",
        "codrug_label": "Oral immunosuppressants (AZA/MMF/TAC/CsA)",
        "codrug_generics": ("AZATHIOPRINE", "MYCOPHENOLATE", "TACROLIMUS", "CYCLOSPORINE", "CICLOSPORIN", "METHOTREXATE"),
        "event_id": "sepsis_opportunistic_comp",
        "negative_control": False,
        "label_anchor": "ULTOMIRIS Sec 5.2 Other infections",
        "window": ("20240701", "MG"),
    },
    {
        "ddi_id": "DDI_FCRN_FCBIOLOGIC_CRISIS",
        "index_drug": "FCRN_CLASS",
        "codrug_label": "Fc-containing biologics / IVIg",
        "codrug_generics": (
            "IMMUNOGLOBULIN",
            "IVIG",
            "RITUXIMAB",
            "RAVULIZUMAB",
            "ECULIZUMAB",
            "GAMUNEX",
            "PRIVIGEN",
            "GAMMAGARD",
            "OCTAGAM",
        ),
        "event_id": "mg_crisis_worsening_comp",
        "negative_control": False,
        "label_anchor": "FcRn class Sec 7.1 Drug Interactions (FcRn blockers lower serum levels of Fc-bearing IgG/mAbs)",
        "window": ("20240701", "MG"),
    },
    {
        "ddi_id": "DDI_NEGCTRL_EFG_PPI_HYPERSENS",
        "index_drug": "EFGARTIGIMOD",
        "codrug_label": "Proton pump inhibitors (negative control)",
        "codrug_generics": ("OMEPRAZOLE", "PANTOPRAZOLE", "ESOMEPRAZOLE", "LANSOPRAZOLE"),
        "event_id": "hypersensitivity_comp",
        "negative_control": True,
        "label_anchor": "Pre-specified non-vacuous negative control (positive background rate; no mechanistic PPI-efgartigimod hypersensitivity interaction)",
        "window": ("20240701", "MG"),
    },
    {
        "ddi_id": "DDI_NEGCTRL_EFG_APAP_PNEUMONIA",
        "index_drug": "EFGARTIGIMOD",
        "codrug_label": "Acetaminophen / paracetamol (negative control)",
        "codrug_generics": ("ACETAMINOPHEN", "PARACETAMOL"),
        "event_id": "pneumonia_pt",
        "negative_control": True,
        "label_anchor": "Pre-specified non-vacuous negative control (positive background rate; no mechanistic acetaminophen-efgartigimod pneumonia interaction)",
        "window": ("20240701", "MG"),
    },
]


# ---------------------------------------------------------------------------
# Strict OpenFDA JSON client (used for verification & unit tests)
# ---------------------------------------------------------------------------

def fetch_openfda_json(
    url: str,
    params: dict[str, Any] | None = None,
    session: requests.Session | None = None,
    max_retries: int = 3,
    timeout: int = 30,
) -> dict[str, Any]:
    """Fetch OpenFDA JSON strictly separating legitimate 0-match NOT_FOUND from real API errors."""
    sess = session or requests.Session()
    last_err: Exception | None = None
    for attempt in range(max_retries):
        resp = sess.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        try:
            payload = resp.json()
        except Exception:
            payload = {}

        if resp.status_code == 404:
            err = payload.get("error") or {}
            code = str(err.get("code", "")).upper()
            msg = str(err.get("message", ""))
            if code == "NOT_FOUND" and "no matches found" in msg.lower():
                return {"meta": {"results": {"total": 0}}, "results": []}
            raise RuntimeError(f"OpenFDA HTTP 404 error ({code or 'UNKNOWN'}): {msg or resp.text[:200]}")

        if resp.status_code == 200:
            if "error" in payload:
                err = payload["error"]
                raise RuntimeError(f"OpenFDA API error payload: {err}")
            if "meta" not in payload or "results" not in payload.get("meta", {}):
                raise RuntimeError(f"Malformed OpenFDA payload missing meta.results: {str(payload)[:200]}")
            return payload

        if resp.status_code in (429, 500, 502, 503, 504):
            last_err = RuntimeError(f"OpenFDA HTTP {resp.status_code}: {resp.text[:200]}")
            if attempt + 1 < max_retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise last_err

        raise RuntimeError(f"OpenFDA unexpected HTTP {resp.status_code}: {resp.text[:200]}")

    raise RuntimeError(f"OpenFDA retries exhausted: {last_err}")


def fetch_openfda_count(
    search_expr: str,
    session: requests.Session | None = None,
    endpoint: str = "https://api.fda.gov/drug/event.json",
) -> int:
    payload = fetch_openfda_json(endpoint, params={"search": search_expr, "limit": 1}, session=session)
    total = payload.get("meta", {}).get("results", {}).get("total")
    if total is None:
        raise RuntimeError(f"Missing meta.results.total for search={search_expr}")
    return int(total)


# ---------------------------------------------------------------------------
# Record Matching, Deduplication, Clustering & Exact Conditional 2x2 Stats
# ---------------------------------------------------------------------------

def norm_ind(val: Any) -> str:
    return " ".join(str(val or "").upper().split())


def drug_entry_matches(drug_entry: dict[str, Any], target: str) -> bool:
    members = CLASS_MEMBERS.get(target, (target,))
    gen_list = [str(x).upper() for x in ((drug_entry.get("openfda") or {}).get("generic_name") or [])]
    blob = " ".join([str(drug_entry.get("medicinalproduct") or "").upper()] + gen_list)
    for m in members:
        tokens = DRUGS[m]
        if any(tok in blob for tok in tokens):
            return True
    return False


def record_matches_drug(rec: dict[str, Any], target: str) -> bool:
    for d in (rec.get("patient") or {}).get("drug") or []:
        if drug_entry_matches(d, target):
            return True
    return False


def record_matches_indication(rec: dict[str, Any], target: str, ind_set: set[str], tier: str) -> bool:
    drugs = (rec.get("patient") or {}).get("drug") or []
    if tier == "report_level_indication":
        has_drug = any(drug_entry_matches(d, target) for d in drugs)
        has_ind = any(norm_ind(d.get("drugindication")) in ind_set for d in drugs)
        return has_drug and has_ind
    if tier == "drug_entry_indication":
        return any(drug_entry_matches(d, target) and norm_ind(d.get("drugindication")) in ind_set for d in drugs)
    if tier == "drug_entry_suspect_char1":
        return any(
            drug_entry_matches(d, target)
            and str(d.get("drugcharacterization", "")).strip() == "1"
            and norm_ind(d.get("drugindication")) in ind_set
            for d in drugs
        )
    raise ValueError(f"Unknown indication tier: {tier}")


def record_has_codrug(rec: dict[str, Any], codrug_tokens: tuple[str, ...]) -> bool:
    for d in (rec.get("patient") or {}).get("drug") or []:
        gen_list = [str(x).upper() for x in ((d.get("openfda") or {}).get("generic_name") or [])]
        blob = " ".join([str(d.get("medicinalproduct") or "").upper()] + gen_list)
        if any(tok in blob for tok in codrug_tokens):
            return True
    return False


def record_matches_endpoint(rec: dict[str, Any], ep: dict[str, Any]) -> bool:
    if ep["mode"] == "death_flag":
        return str(rec.get("seriousnessdeath", "")).strip() == "1"
    pts = {norm_ind(r.get("reactionmeddrapt")) for r in ((rec.get("patient") or {}).get("reaction") or [])}
    return bool(pts & ep["pts"])


def drop_overlap(
    rec_a: list[dict[str, Any]], rec_b: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    ids_a = {str(r["safetyreportid"]) for r in rec_a}
    ids_b = {str(r["safetyreportid"]) for r in rec_b}
    shared = ids_a & ids_b
    out_a = [r for r in rec_a if str(r["safetyreportid"]) not in shared]
    out_b = [r for r in rec_b if str(r["safetyreportid"]) not in shared]
    return out_a, out_b, len(shared)


def age_in_years(rec: dict[str, Any]) -> float | None:
    pat = rec.get("patient") or {}
    raw = str(pat.get("patientonsetage") or "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    if val < 0 or not math.isfinite(val):
        return None
    unit = str(pat.get("patientonsetageunit") or "").strip().upper()
    if unit in ("801", "YR", ""):
        yr = val
    elif unit in ("800", "DEC"):
        yr = val * 10.0
    elif unit in ("802", "MON"):
        yr = val / 12.0
    elif unit in ("803", "WK"):
        yr = val / 52.1775
    elif unit in ("804", "DY"):
        yr = val / 365.25
    elif unit in ("805", "HR"):
        yr = val / 8766.0
    else:
        return None
    return yr if 0.0 <= yr <= 115.0 else None


def safe_fisher_2x2(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Exact two-sided Fisher test + Woolf/exact conditional OR & 95% CI.

    When any cell is zero, uses scipy.stats.contingency.odds_ratio(..., kind='conditional')
    so zero-event comparisons report exact conditional OR = 0.0 or inf with exact 95% bounds
    instead of artificially inflated Haldane-Anscombe point estimates.
    """
    a, b, c, d = int(a), int(b), int(c), int(d)
    if min(a, b, c, d) < 0 or (a + b) == 0 or (c + d) == 0:
        return {
            "or_reported": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "fisher_p": float("nan"),
            "or_method": "insufficient_denominator",
            "proportion_ratio": float("nan"),
        }
    table = np.array([[a, b], [c, d]], dtype=int)
    _, p_val = stats.fisher_exact(table, alternative="two-sided")
    p_a = a / (a + b)
    p_c = c / (c + d)
    prop_ratio = (p_a / p_c) if p_c > 0 else (float("inf") if p_a > 0 else float("nan"))

    if a > 0 and b > 0 and c > 0 and d > 0:
        or_val = (a * d) / (b * c)
        se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
        ci_lo = math.exp(math.log(or_val) - 1.959963984540054 * se)
        ci_hi = math.exp(math.log(or_val) + 1.959963984540054 * se)
        method = "exact_unadjusted_woolf_ci"
    else:
        res = scipy_odds_ratio(table, kind="conditional")
        ci = res.confidence_interval(confidence_level=0.95)
        or_val = float(res.statistic)
        ci_lo = float(ci.low)
        ci_hi = float(ci.high)
        method = "exact_conditional_mle_zero_cell"

    def _r(x: float) -> float:
        return round(x, 4) if math.isfinite(x) else x

    return {
        "or_reported": _r(or_val),
        "ci95_low": _r(ci_lo),
        "ci95_high": _r(ci_hi),
        "fisher_p": float(p_val),
        "or_method": method,
        "proportion_ratio": _r(prop_ratio),
    }


def run_pairwise_endpoints(
    comparison_id: str,
    stratum_label: str,
    drug_a: str,
    drug_b: str,
    rec_a: list[dict[str, Any]],
    rec_b: list[dict[str, Any]],
    tier: str,
    window: str,
) -> list[dict[str, Any]]:
    na, nb = len(rec_a), len(rec_b)
    rows: list[dict[str, Any]] = []
    for ep in ENDPOINTS:
        ea = sum(1 for r in rec_a if record_matches_endpoint(r, ep))
        eb = sum(1 for r in rec_b if record_matches_endpoint(r, ep))
        st = safe_fisher_2x2(ea, na - ea, eb, nb - eb)
        rows.append(
            {
                "comparison_id": comparison_id,
                "stratum_label": stratum_label,
                "indication_tier": tier,
                "window": window,
                "drug_a": drug_a,
                "drug_b": drug_b,
                "endpoint_id": ep["endpoint_id"],
                "endpoint_label": ep["label"],
                "endpoint_kind": ep["kind"],
                "endpoint_domain": ep["domain"],
                "n_a_events": ea,
                "n_a_total": na,
                "pct_a": round(100.0 * ea / na, 3) if na else float("nan"),
                "n_b_events": eb,
                "n_b_total": nb,
                "pct_b": round(100.0 * eb / nb, 3) if nb else float("nan"),
                "or_reported": st["or_reported"],
                "ci95_low": st["ci95_low"],
                "ci95_high": st["ci95_high"],
                "fisher_p": st["fisher_p"],
                "or_method": st["or_method"],
                "proportion_ratio": st["proportion_ratio"],
            }
        )
    return rows


def bh_adjust_endpoints(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fdr_bh"] = np.nan
    for (_, _), grp in df.groupby(["comparison_id", "indication_tier"], sort=False):
        mask = grp["fisher_p"].notna() & np.isfinite(grp["fisher_p"].astype(float))
        idx = grp.index[mask]
        if len(idx) > 0:
            _, q, _, _ = multipletests(df.loc[idx, "fisher_p"].astype(float), method="fdr_bh")
            df.loc[idx, "fdr_bh"] = q
    return df


def compute_duration_summary(records: list[dict[str, Any]], drug: str) -> dict[str, Any]:
    """Compute median start-to-stop/receipt duration in days (explicitly not clinical time-to-onset)."""
    days: list[int] = []
    for rec in records:
        rcv = str(rec.get("receivedate") or "")
        for d in (rec.get("patient") or {}).get("drug") or []:
            if not drug_entry_matches(d, drug):
                continue
            sd = str(d.get("drugstartdate") or "")
            ed = str(d.get("drugenddate") or "") or rcv
            if len(sd) == 8 and sd.isdigit() and len(ed) == 8 and ed.isdigit():
                try:
                    d0 = dt.date(int(sd[:4]), int(sd[4:6]), int(sd[6:8]))
                    d1 = dt.date(int(ed[:4]), int(ed[4:6]), int(ed[6:8]))
                    diff = (d1 - d0).days
                    if 0 <= diff <= 3650:
                        days.append(diff)
                        break
                except ValueError:
                    pass
    arr = np.array(days, dtype=float)
    return {
        "n_reports": len(records),
        "n_with_dates": len(days),
        "median_days": round(float(np.median(arr)), 1) if len(arr) else float("nan"),
        "iqr_low_days": round(float(np.percentile(arr, 25)), 1) if len(arr) else float("nan"),
        "iqr_high_days": round(float(np.percentile(arr, 75)), 1) if len(arr) else float("nan"),
    }


def deduplicate_patient_clusters(records: list[dict[str, Any]], ep: dict[str, Any]) -> dict[str, int]:
    """Heuristic union-find clustering on exposed arm to bound residual multi-source duplication."""
    n = len(records)
    if n == 0:
        return {"n_clusters": 0, "a_clusters": 0, "n_collapsed": 0, "max_cluster_size": 0}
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

    sigs = []
    for r in records:
        pat = r.get("patient") or {}
        pts = {norm_ind(x.get("reactionmeddrapt")) for x in (pat.get("reaction") or []) if x.get("reactionmeddrapt")}
        sigs.append(
            (
                str(r.get("occurcountry") or "").upper(),
                str(pat.get("patientonsetage") or ""),
                str(pat.get("patientonsetageunit") or ""),
                str(pat.get("patientsex") or ""),
                pts,
                record_matches_endpoint(r, ep),
            )
        )
    # Index by country to avoid O(N^2) across large unrelated cohorts
    by_country: dict[str, list[int]] = {}
    for i, s in enumerate(sigs):
        if s[0]:
            by_country.setdefault(s[0], []).append(i)
    for idxs in by_country.values():
        if len(idxs) > 1200:
            # Bucket further by age+sex when country pool is very large
            sub_b: dict[tuple[str, str], list[int]] = {}
            for i in idxs:
                sub_b.setdefault((sigs[i][1], sigs[i][3]), []).append(i)
            buckets = list(sub_b.values())
        else:
            buckets = [idxs]
        for b in buckets:
            m = len(b)
            for p1 in range(m):
                i = b[p1]
                ci, ai, ui, si, pts_i, _ = sigs[i]
                for p2 in range(p1 + 1, m):
                    j = b[p2]
                    _, aj, uj, sj, pts_j, _ = sigs[j]
                    if not pts_i or not pts_j:
                        continue
                    inter = len(pts_i & pts_j)
                    if inter == 0:
                        continue
                    jacc = inter / len(pts_i | pts_j)
                    same_demo = bool(ai and ai == aj and ui == uj and si and si == sj)
                    if (same_demo and (jacc >= 0.40 or inter >= 5)) or (len(pts_i) >= 3 and len(pts_j) >= 3 and jacc >= 0.70):
                        union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    a_clust = sum(1 for idxs in clusters.values() if any(sigs[i][5] for i in idxs))
    return {
        "n_clusters": len(clusters),
        "a_clusters": a_clust,
        "n_collapsed": n - len(clusters),
        "max_cluster_size": max(len(v) for v in clusters.values()),
    }


def count_fda_indications(ind_text: str) -> tuple[int, list[str]]:
    """Extract numbered Section 1.x indication headings or fall back to 1 when unnumbered."""
    matches = re.findall(r"\b1\.(\d+)\s+([A-Z][A-Za-z0-9 ,/\-()]{3,90}?)(?=\s+[A-Z][a-z]+|\s*\(|\s*is indicated)", ind_text)
    seen: list[str] = []
    for num, title in matches:
        label = f"1.{num} {title.strip().rstrip('.')}"
        if label not in seen:
            seen.append(label)
    if seen:
        return len(seen), seen
    return (1, ["1 Indications and Usage (single indication)"]) if ind_text.strip() else (0, [])


if __name__ == "__main__":
    print("Shared FcRn FAERS & label engine loaded:", len(DRUGS), "drugs,", len(ENDPOINTS), "endpoints,", len(DDI_SCENARIOS), "DDI scenarios")
