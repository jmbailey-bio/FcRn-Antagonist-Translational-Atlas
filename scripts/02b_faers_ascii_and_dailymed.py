#!/usr/bin/env python3
"""FDA FAERS quarterly ASCII pharmacovigilance (2024Q3-2026Q3) and 2026 DailyMed
SPL prescribing-information audit for FcRn antagonists vs Complement C5
inhibitors in generalized myasthenia gravis (gMG) and CIDP.

Reads official FDA FAERS ASCII zips from .cache/faers_ascii/ with automatic
fallback download from fis.fda.gov. Zero local user paths are hardcoded.
OpenFDA JSON error-handling policy (HTTP 404 NOT_FOUND/'No matches found' -> 0;
raise RuntimeError on ENDPOINT_NOT_FOUND or exhausted retries) lives in
scripts/02_openfda_faers_ddi_and_labels.py.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
FAERS_DIR = ROOT / ".cache" / "faers_ascii"
LABEL_CACHE = ROOT / ".cache" / "dailymed"
RESULTS = ROOT / "results"
FAERS_DIR.mkdir(parents=True, exist_ok=True)
LABEL_CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

_spec = importlib.util.spec_from_file_location("faers_core", ROOT / "scripts" / "02_openfda_faers_ddi_and_labels.py")
assert _spec and _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

QUARTERS = ["2024Q3", "2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1", "2026Q2", "2026Q3"]
FULL_START = "20240701"
IMAAVY_START = "20250429"  # FDA approval date of nipocalimab (IMAAVY) for gMG

USER_AGENT = "FcRn-Antagonist-Translational-Atlas/1.0 (academic)"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = USER_AGENT

EUROPEAN_COUNTRIES = {
    "EU", "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE",
    "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
    "GB", "UK", "CH", "NO", "IS", "LI",
}
HP_OCCP_CODES = {"MD", "PH", "OT", "HP"}
AGE_UNIT_MAP = {"YR": "801", "MON": "802", "WK": "803", "DY": "804", "HR": "805", "DEC": "800"}
SERIOUS_OUTCOMES = {"DE", "LT", "HO", "DS", "CA", "RI", "OT"}

ALL_DDI_CODRUG_TOKENS = sorted({g.upper() for sc in mod.DDI_SCENARIOS for g in sc["codrug_generics"]})

LABEL_BRANDS = [
    ("VYVGART", "EFGARTIGIMOD ALFA", "FcRn antagonist (IV)", "efgartigimod", False),
    ("VYVGART HYTRULO", "EFGARTIGIMOD ALFA / HYALURONIDASE-QVFC", "FcRn antagonist (SC PH20)", "hytrulo", True),
    ("RYSTIGGO", "ROZANOLIXIZUMAB-NOLI", "FcRn antagonist (SC IgG4 mAb)", "rozanolixizumab", False),
    ("IMAAVY", "NIPOCALIMAB-AAHU", "FcRn antagonist (IV IgG1 mAb)", "nipocalimab", False),
    ("ULTOMIRIS", "RAVULIZUMAB-CWVZ", "Complement C5 inhibitor (IV/SC mAb)", "ravulizumab", False),
    ("SOLIRIS", "ECULIZUMAB", "Complement C5 inhibitor (IV mAb)", "eculizumab", False),
    ("ZILBRYSQ", "ZILUCOPLAN", "Complement C5 inhibitor (SC macrocyclic peptide)", "zilucoplan", False),
]


# ---------------------------------------------------------------------------
# 1. Official 2026 DailyMed SPL XML Prescribing Information Audit
# ---------------------------------------------------------------------------

def _spl_section_text(root: ET.Element, loinc_code: str) -> str:
    ns = {"hl7": "urn:hl7-org:v3"}
    chunks: list[str] = []
    for sec in root.findall(".//hl7:section", ns):
        el = sec.find("hl7:code", ns)
        if el is not None and el.attrib.get("code") == loinc_code:
            txt = " ".join(" ".join(sec.itertext()).split())
            if txt:
                chunks.append(txt)
    return " ".join(chunks)


def _spl_section_subtitles(root: ET.Element, loinc_code: str) -> list[str]:
    """Extract clean subsection <title> strings directly from HL7 SPL XML."""
    ns = {"hl7": "urn:hl7-org:v3"}
    out: list[str] = []
    for sec in root.findall(".//hl7:section", ns):
        el = sec.find("hl7:code", ns)
        if el is not None and el.attrib.get("code") == loinc_code:
            for t in sec.findall(".//hl7:component/hl7:section/hl7:title", ns):
                txt = " ".join("".join(t.itertext()).split()).strip().rstrip(".")
                if txt and txt not in out:
                    out.append(txt)
    return out


def _spl_effective_date(root: ET.Element) -> str:
    ns = {"hl7": "urn:hl7-org:v3"}
    et_el = root.find("hl7:effectiveTime", ns)
    raw = str(et_el.attrib.get("value") or "").strip() if et_el is not None else ""
    if len(raw) >= 8 and raw[:8].isdigit():
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
    return ""


def _spl_indication_items(root: ET.Element, loinc_code: str = "34067-9") -> list[str]:
    """Extract exact FDA indications from Section 1 subsection titles or bulleted <item> lists."""
    subtitles = _spl_section_subtitles(root, loinc_code)
    if subtitles:
        return subtitles
    ns = {"hl7": "urn:hl7-org:v3"}
    items: list[str] = []
    for sec in root.findall(".//hl7:section", ns):
        el = sec.find("hl7:code", ns)
        if el is not None and el.attrib.get("code") == loinc_code:
            for it in sec.findall(".//hl7:list/hl7:item", ns):
                txt = " ".join("".join(it.itertext()).split()).strip().rstrip(".;")
                # Strip trailing "( 1 )" section references
                txt = re.sub(r"\s*\(\s*1(?:\.\d+)?\s*\)\s*$", "", txt).strip()
                if txt and txt not in items:
                    items.append(txt)
            if items:
                return items
    return []
def _spl_approval_and_sponsor(root: ET.Element, fallback_blob: str) -> tuple[str, str]:
    ns = {"hl7": "urn:hl7-org:v3"}
    app_num = ""
    for el in root.findall(".//hl7:approval/hl7:id", ns):
        ext = str(el.attrib.get("extension") or "").strip()
        if re.match(r"^(BLA|NDA)\d{6}$", ext, re.I):
            app_num = ext.upper()
            break
    if not app_num:
        m = re.search(r"\b(BLA|NDA)\s*(\d{6})\b", fallback_blob, re.I)
        if m:
            app_num = (m.group(1) + m.group(2)).upper()
    sponsor = ""
    org = root.find(".//hl7:author//hl7:representedOrganization/hl7:name", ns)
    if org is not None and org.text:
        sponsor = " ".join(org.text.split())
    return app_num, sponsor


def audit_dailymed_labels() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    excerpts: dict[str, Any] = {}
    for brand, generic, drug_class, title_key, require_hytrulo in LABEL_BRANDS:
        resp = SESSION.get(
            "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json",
            params={"drug_name": brand, "pagesize": 10},
            timeout=40,
        )
        resp.raise_for_status()
        hits = resp.json().get("data") or []
        chosen = None
        for h in hits:
            t_low = str(h.get("title") or "").lower()
            if require_hytrulo and "hytrulo" not in t_low:
                continue
            if (not require_hytrulo) and brand == "VYVGART" and "hytrulo" in t_low:
                continue
            if title_key in t_low or brand.lower() in t_low:
                chosen = h
                break
        if chosen is None:
            raise RuntimeError(f"DailyMed SPL NOT_FOUND for brand {brand}: {hits[:3]}")

        setid = chosen["setid"]
        xml_path = LABEL_CACHE / f"dailymed_{setid}.xml"
        if not xml_path.exists():
            r_xml = SESSION.get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml", timeout=60)
            r_xml.raise_for_status()
            xml_path.write_bytes(r_xml.content)

        raw_xml = xml_path.read_text(encoding="utf-8", errors="replace")
        root = ET.fromstring(raw_xml)
        full_text = " ".join(" ".join(root.itertext()).split())

        bw = _spl_section_text(root, "34066-1")
        ind = _spl_section_text(root, "34067-9")
        wp = _spl_section_text(root, "43685-7")
        ar = _spl_section_text(root, "34084-4")
        ddi = _spl_section_text(root, "34073-7")
        cp = _spl_section_text(root, "34090-1")

        app_num, sponsor = _spl_approval_and_sponsor(root, full_text)
        m_init = re.search(r"Initial U\.S\. Approval:\s*(\d{4})", full_text)
        init_year = m_init.group(1) if m_init else ""
        eff_date = _spl_effective_date(root)

        # Extract clean XML Section 1 indications & Section 5 subsections (no regex truncation!)
        xml_inds = _spl_indication_items(root, "34067-9")
        if xml_inds:
            ind_titles = xml_inds
            n_ind = len(ind_titles)
        else:
            n_ind, ind_titles = mod.count_fda_indications(ind)

        sec5_list = _spl_section_subtitles(root, "43685-7")
        ind_waiha = bool(re.search(r"warm autoimmune hemolytic anemia|wAIHA", ind, re.I))

        has_boxed = bool(bw.strip())
        has_rems_mening = bool(re.search(r"meningococcal|REMS", bw + " " + wp, re.I))
        sec5_aseptic = bool(re.search(r"aseptic meningitis", wp, re.I))
        sec5_infections = bool(re.search(r"\binfection", wp, re.I))
        sec5_hypersens = bool(re.search(r"hypersensitivity|anaphylax|angioedema", wp, re.I))
        sec5_infusion = bool(re.search(r"infusion[- ]related|injection[- ]related|injection[- ]site", wp, re.I))
        sec5_lipid = bool(re.search(r"cholesterol|lipid|low[- ]density lipoprotein|LDL", wp, re.I))
        sec6_or_12_lipid = bool(re.search(r"cholesterol|lipid|low[- ]density lipoprotein|LDL|triglycerid", ar + " " + cp, re.I))
        sec6_or_12_albumin = bool(re.search(r"\balbumin\b", wp + " " + ar + " " + cp, re.I))
        sec7_fc_biologics = bool(re.search(r"FcRn|closely related|Fc[- ]containing|monoclonal antibod|immunoglobulin|IgG", ddi, re.I))
        sec5_live_vaccines = bool(re.search(r"live[- ]attenuated|live vaccine", wp + " " + ddi, re.I))
        ind_gmg = bool(re.search(r"myasthenia gravis", ind, re.I))
        ind_cidp = bool(re.search(r"chronic inflammatory demyelinating", ind, re.I))

        rows.append(
            {
                "brand": brand,
                "generic": generic,
                "drug_class": drug_class,
                "application_number": app_num,
                "sponsor": sponsor,
                "initial_us_approval_year": init_year,
                "spl_effective_date": eff_date,
                "spl_published_date": chosen.get("published_date", ""),
                "spl_set_id": setid,
                "n_fda_indications": n_ind,
                "indication_sections": "; ".join(ind_titles),
                "indicated_gmg": ind_gmg,
                "indicated_cidp": ind_cidp,
                "indicated_waiha": ind_waiha,
                "has_boxed_warning": has_boxed,
                "rems_meningococcal_warning": has_rems_mening,
                "sec5_aseptic_meningitis": sec5_aseptic,
                "sec5_infections": sec5_infections,
                "sec5_hypersensitivity": sec5_hypersens,
                "sec5_infusion_or_injection": sec5_infusion,
                "sec5_lipid_cholesterol": sec5_lipid,
                "sec6_or_12_lipid_cholesterol": sec6_or_12_lipid,
                "label_mentions_albumin": sec6_or_12_albumin,
                "sec7_fc_biologic_interaction": sec7_fc_biologics,
                "live_vaccine_precaution": sec5_live_vaccines,
                "sec5_subsections": "; ".join(sec5_list[:8]),
                "boxed_warning_chars": len(bw),
                "warnings_chars": len(wp),
                "adverse_reactions_chars": len(ar),
                "ddi_chars": len(ddi),
                "source": "DailyMed SPL XML v2 (2026 live pull)",
            }
        )
        excerpts[brand] = {
            "spl_set_id": setid,
            "application_number": app_num,
            "published_date": chosen.get("published_date", ""),
            "boxed_warning_full": bw,
            "indications_and_usage_full": ind,
            "warnings_and_precautions_full": wp,
            "adverse_reactions_excerpt": ar[:6000],
            "drug_interactions_full": ddi,
            "clinical_pharmacology_excerpt": cp[:6000],
        }
        print(
            f"LABEL {brand:16s} | {app_num:10s} | init={init_year} | pub={chosen.get('published_date')} | "
            f"BW={has_boxed} | Sec5_Aseptic={sec5_aseptic} | Sec5_Lipid={sec5_lipid} | Sec6/12_Lipid={sec6_or_12_lipid} | Albumin={sec6_or_12_albumin}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "fda_label_warnings.csv", index=False)
    (RESULTS / "fda_2026_label_excerpts.json").write_text(json.dumps(excerpts, indent=2), encoding="utf-8")
    return df


# ---------------------------------------------------------------------------
# 2. FDA FAERS ASCII Quarterly Archive Loader (2024Q3-2026Q3)
# ---------------------------------------------------------------------------

def ensure_faers_archive(quarter: str) -> Path:
    path = FAERS_DIR / f"faers_ascii_{quarter}.zip"
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    url = f"https://fis.fda.gov/content/Exports/faers_ascii_{quarter}.zip"
    print(f"Downloading missing FAERS archive {quarter} from {url}...", flush=True)
    resp = SESSION.get(url, timeout=300, stream=True)
    if resp.status_code == 404:
        raise RuntimeError(f"FAERS archive NOT_FOUND at {url}")
    resp.raise_for_status()
    with path.open("wb") as fh:
        for chunk in resp.iter_content(chunk_size=262144):
            if chunk:
                fh.write(chunk)
    return path


def _zip_member(zf: zipfile.ZipFile, kind: str) -> str:
    hits = [n for n in zf.namelist() if re.search(rf"{kind}\d{{2}}Q\d\.TXT$", n.upper()) or n.upper().endswith(f"{kind}.TXT")]
    if not hits:
        hits = [n for n in zf.namelist() if kind in Path(n).name.upper() and n.upper().endswith(".TXT")]
    if not hits:
        raise RuntimeError(f"Missing {kind} member in {zf.filename}")
    return hits[0]


def _iter_faers_rows(zf: zipfile.ZipFile, kind: str):
    name = _zip_member(zf, kind)
    raw = zf.read(name).decode("latin-1", errors="replace")
    reader = csv.reader(io.StringIO(raw), delimiter="$")
    header = [h.strip().lower() for h in next(reader)]
    hlen = len(header)
    for row in reader:
        if len(row) < hlen:
            row = row + [""] * (hlen - len(row))
        yield dict(zip(header, (c.strip() for c in row)))


def _hit_index_drugs(name: str, prod_ai: str) -> list[str]:
    blob = f"{name} {prod_ai}".upper()
    return [drug for drug, tokens in mod.DRUGS.items() if any(tok in blob for tok in tokens)]


def _hit_codrug(name: str, prod_ai: str) -> bool:
    blob = f"{name} {prod_ai}".upper()
    return any(tok in blob for tok in ALL_DDI_CODRUG_TOKENS)


def _indi_family(pt: str) -> str:
    up = " ".join(pt.upper().split())
    if up in mod.MG_INDICATIONS:
        return "MG"
    if up in mod.CIDP_INDICATIONS:
        return "CIDP"
    return ""


def load_faers_quarters() -> tuple[list[dict[str, Any]], str, int]:
    by_primary: dict[str, dict[str, Any]] = {}
    deleted_caseids: set[str] = set()

    for quarter in QUARTERS:
        zpath = ensure_faers_archive(quarter)
        print(f"Parsing FAERS ASCII {quarter}...", flush=True)
        with zipfile.ZipFile(zpath) as zf:
            for dname in [n for n in zf.namelist() if "DELETE" in n.upper() and n.upper().endswith(".TXT")]:
                for line in zf.read(dname).decode("latin-1", errors="replace").splitlines():
                    cid = line.strip()
                    if cid.isdigit():
                        deleted_caseids.add(cid)

            indi_ids: dict[str, set[str]] = {}
            indi_seq: dict[tuple[str, str], list[tuple[str, str]]] = {}
            for row in _iter_faers_rows(zf, "INDI"):
                raw_pt = row.get("indi_pt", "")
                fam = _indi_family(raw_pt)
                if fam:
                    pid = row["primaryid"]
                    indi_ids.setdefault(pid, set()).add(fam)
                    indi_seq.setdefault((pid, row.get("indi_drug_seq", "")), []).append((fam, raw_pt.strip()))
            if not indi_ids:
                continue

            demo: dict[str, dict[str, str]] = {}
            for row in _iter_faers_rows(zf, "DEMO"):
                pid = row.get("primaryid", "")
                if pid in indi_ids:
                    demo[pid] = row

            drugs: dict[str, list[dict[str, str]]] = {}
            for row in _iter_faers_rows(zf, "DRUG"):
                pid = row.get("primaryid", "")
                if pid in demo:
                    drugs.setdefault(pid, []).append(row)

            ther: dict[tuple[str, str], tuple[str, str]] = {}
            for row in _iter_faers_rows(zf, "THER"):
                pid = row.get("primaryid", "")
                if pid in demo:
                    seq = row.get("dsg_drug_seq", "")
                    sd = row.get("start_dt", "")
                    ed = row.get("end_dt", "")
                    if sd or ed:
                        prev_t = ther.get((pid, seq))
                        if prev_t is None or (len(sd) == 8 and len(prev_t[0]) != 8):
                            ther[(pid, seq)] = (sd, ed)

            reac: dict[str, list[str]] = {}
            for row in _iter_faers_rows(zf, "REAC"):
                pid = row.get("primaryid", "")
                if pid in demo and row.get("pt"):
                    reac.setdefault(pid, []).append(row["pt"])

            outc: dict[str, set[str]] = {}
            for row in _iter_faers_rows(zf, "OUTC"):
                pid = row.get("primaryid", "")
                if pid in demo and row.get("outc_cod"):
                    outc.setdefault(pid, set()).add(row["outc_cod"].upper())

        for pid, drow in demo.items():
            drug_rows = []
            saw_index = False
            saw_codrug = False
            for drug in drugs.get(pid, []):
                role = drug.get("role_cod", "").upper()
                char = "1" if role == "PS" else "3" if role == "I" else "2"
                seq = drug.get("drug_seq", "")
                fam_pairs = indi_seq.get((pid, seq), [])
                families = {fp[0] for fp in fam_pairs}
                indi_pts = {fp[0]: fp[1] for fp in fam_pairs}
                hits = _hit_index_drugs(drug.get("drugname", ""), drug.get("prod_ai", ""))
                if hits:
                    saw_index = True
                if not saw_codrug and _hit_codrug(drug.get("drugname", ""), drug.get("prod_ai", "")):
                    saw_codrug = True
                sd, ed = ther.get((pid, seq), ("", ""))
                drug_rows.append(
                    {
                        "name": drug.get("drugname", ""),
                        "prod_ai": drug.get("prod_ai", ""),
                        "char": char,
                        "generics": hits,
                        "families": families,
                        "indi_pts": indi_pts,
                        "dose_form": drug.get("dose_form", ""),
                        "route": drug.get("route", ""),
                        "start_dt": sd,
                        "end_dt": ed,
                    }
                )
            if not (saw_index or saw_codrug):
                continue

            occr = drow.get("occr_country", "").strip()
            rptr = drow.get("reporter_country", "").strip()
            country = (
                occr
                if occr.upper() not in {"", "COUNTRY NOT SPECIFIED"}
                else (rptr if rptr.upper() not in {"", "COUNTRY NOT SPECIFIED"} else "")
            )
            by_primary[pid] = {
                "primaryid": pid,
                "caseid": drow.get("caseid", ""),
                "caseversion": int(drow.get("caseversion") or 0),
                "fda_dt": drow.get("fda_dt") or drow.get("rept_dt") or "",
                "init_fda_dt": drow.get("init_fda_dt") or "",
                "families": indi_ids.get(pid, set()),
                "saw_index": saw_index,
                "age": drow.get("age", ""),
                "age_cod": drow.get("age_cod", "").upper(),
                "sex": drow.get("sex", ""),
                "occp_cod": drow.get("occp_cod", "").upper(),
                "country": country,
                "drugs": drug_rows,
                "pts": reac.get(pid, []),
                "outcomes": outc.get(pid, set()),
                "quarter": quarter,
            }

    # Apply official FDA DELETE exclusions and retain strictly latest caseversion per caseid
    best: dict[str, dict[str, Any]] = {}
    n_deleted = 0
    for rec in by_primary.values():
        cid = rec["caseid"]
        if cid in deleted_caseids:
            n_deleted += 1
            continue
        prev = best.get(cid)
        if prev is None or rec["caseversion"] > prev["caseversion"] or (
            rec["caseversion"] == prev["caseversion"] and int(rec["primaryid"]) > int(prev["primaryid"])
        ):
            best[cid] = rec

    records = list(best.values())
    dates = [r["fda_dt"] for r in records if len(r["fda_dt"]) == 8 and r["fda_dt"].isdigit()]
    max_dt = max(dates) if dates else "20260930"
    return records, max_dt, n_deleted


def to_slim(rec: dict[str, Any], family: str) -> dict[str, Any]:
    serious = "1" if (rec["outcomes"] & SERIOUS_OUTCOMES) else ""
    death = "1" if "DE" in rec["outcomes"] else ""
    drugs = []
    for d in rec["drugs"]:
        ind_pt = d["indi_pts"].get(family, "")
        gen_list = list(d["generics"])
        if d.get("prod_ai"):
            gen_list.append(d["prod_ai"])
        drugs.append(
            {
                "medicinalproduct": d["name"],
                "drugcharacterization": d["char"],
                "drugindication": ind_pt,
                "drugdosageform": d.get("dose_form", ""),
                "drugadministrationroute": d.get("route", ""),
                "drugstartdate": d.get("start_dt", ""),
                "drugenddate": d.get("end_dt", ""),
                "openfda": {"generic_name": gen_list},
            }
        )
    sex = {"1": "1", "2": "2", "M": "1", "F": "2"}.get(rec["sex"].upper(), rec["sex"])
    return {
        "safetyreportid": rec["caseid"],
        "receivedate": rec["fda_dt"],
        "init_fda_dt": rec.get("init_fda_dt", ""),
        "quarter": rec["quarter"],
        "serious": serious,
        "seriousnessdeath": death,
        "occurcountry": rec["country"],
        "primarysourcecountry": rec["country"],
        "occp_cod": rec.get("occp_cod", ""),
        "patient": {
            "patientonsetage": rec["age"],
            "patientonsetageunit": AGE_UNIT_MAP.get(rec["age_cod"], rec["age_cod"]),
            "patientsex": sex,
            "reaction": [{"reactionmeddrapt": pt} for pt in rec["pts"]],
            "drug": drugs,
        },
    }


def in_window(rec: dict[str, Any], start: str, end: str, date_field: str = "fda_dt") -> bool:
    day = rec.get(date_field, "") or ""
    return len(day) == 8 and day.isdigit() and start <= day <= end


def summarize_demographics(records: list[dict[str, Any]], group_id: str, cohort: str, drug: str, scope: str) -> dict[str, Any]:
    n = len(records)
    n_us = n_jp = n_eu = n_other_non_us = n_missing_country = 0
    n_serious = n_death = n_female = n_male = 0
    n_md = n_hp = n_cn = n_other_occ = 0
    ages: list[float] = []
    for r in records:
        c = str(r.get("occurcountry") or "").upper().strip()
        if not c:
            n_missing_country += 1
        elif c == "US":
            n_us += 1
        elif c == "JP":
            n_jp += 1
        elif c in EUROPEAN_COUNTRIES:
            n_eu += 1
        else:
            n_other_non_us += 1
        if str(r.get("serious", "")).strip() == "1":
            n_serious += 1
        if str(r.get("seriousnessdeath", "")).strip() == "1":
            n_death += 1
        sex = str((r.get("patient") or {}).get("patientsex") or "").strip()
        if sex == "2":
            n_female += 1
        elif sex == "1":
            n_male += 1
        occ = str(r.get("occp_cod", "")).upper().strip()
        if occ == "MD":
            n_md += 1
            n_hp += 1
        elif occ in HP_OCCP_CODES:
            n_hp += 1
        elif occ == "CN":
            n_cn += 1
        else:
            n_other_occ += 1
        ay = mod.age_in_years(r)
        if ay is not None:
            ages.append(ay)

    n_non_us = n_jp + n_eu + n_other_non_us
    arr = np.array(ages, dtype=float)
    n_age = len(arr)
    n_ge60 = int((arr >= 60.0).sum()) if n_age else 0
    n_ge65 = int((arr >= 65.0).sum()) if n_age else 0

    def _pct(k: int, denom: int) -> float:
        return round(100.0 * k / denom, 2) if denom else float("nan")

    return {
        "group_id": group_id,
        "cohort": cohort,
        "drug": drug,
        "scope": scope,
        "n_total": n,
        "n_us": n_us,
        "us_pct": _pct(n_us, n),
        "n_non_us": n_non_us,
        "non_us_pct": _pct(n_non_us, n),
        "n_jp": n_jp,
        "jp_pct": _pct(n_jp, n),
        "n_eu": n_eu,
        "eu_pct": _pct(n_eu, n),
        "n_other_non_us": n_other_non_us,
        "n_missing_country": n_missing_country,
        "n_female": n_female,
        "female_pct_known_sex": _pct(n_female, n_female + n_male),
        "n_male": n_male,
        "n_serious": n_serious,
        "serious_pct": _pct(n_serious, n),
        "n_death": n_death,
        "death_pct": _pct(n_death, n),
        "n_md": n_md,
        "md_pct": _pct(n_md, n),
        "n_hp": n_hp,
        "hp_pct": _pct(n_hp, n),
        "n_cn": n_cn,
        "cn_pct": _pct(n_cn, n),
        "n_other_or_missing_occ": n_other_occ,
        "n_with_age": n_age,
        "age_missing_pct": _pct(n - n_age, n),
        "median_age_yr": round(float(np.median(arr)), 1) if n_age else float("nan"),
        "age_iqr_low": round(float(np.percentile(arr, 25)), 1) if n_age else float("nan"),
        "age_iqr_high": round(float(np.percentile(arr, 75)), 1) if n_age else float("nan"),
        "n_age_ge60": n_ge60,
        "age_ge60_pct": _pct(n_ge60, n_age),
        "n_age_ge65": n_ge65,
        "age_ge65_pct": _pct(n_ge65, n_age),
    }


def analyze_faers(records: list[dict[str, Any]], max_dt: str, n_deleted: int) -> None:
    end = max_dt or "20260930"
    index_records = [r for r in records if r.get("saw_index")]

    cohorts = {
        "MG_2024Q3": (
            "MG",
            FULL_START,
            "fda_dt",
            ["EFGARTIGIMOD", "ROZANOLIXIZUMAB", "NIPOCALIMAB", "RAVULIZUMAB", "ECULIZUMAB", "ZILUCOPLAN", "FCRN_CLASS", "C5_CLASS"],
            mod.MG_INDICATIONS,
        ),
        "MG_20250429": (
            "MG",
            IMAAVY_START,
            "fda_dt",
            ["NIPOCALIMAB", "EFGARTIGIMOD", "ROZANOLIXIZUMAB", "RAVULIZUMAB", "ECULIZUMAB", "ZILUCOPLAN", "FCRN_CLASS", "C5_CLASS"],
            mod.MG_INDICATIONS,
        ),
        "MG_20250429_init": (
            "MG",
            IMAAVY_START,
            "init_fda_dt",
            ["NIPOCALIMAB", "EFGARTIGIMOD", "ROZANOLIXIZUMAB", "RAVULIZUMAB", "ECULIZUMAB", "ZILUCOPLAN", "FCRN_CLASS", "C5_CLASS"],
            mod.MG_INDICATIONS,
        ),
        "CIDP_2024Q3": (
            "CIDP",
            FULL_START,
            "fda_dt",
            ["EFGARTIGIMOD"],
            mod.CIDP_INDICATIONS,
        ),
    }

    stored: dict[tuple[str, str], list[dict[str, Any]]] = {}
    stratum_rows: list[dict[str, Any]] = []
    align_rows: list[dict[str, Any]] = []
    qtrend_rows: list[dict[str, Any]] = []
    demo_rows: list[dict[str, Any]] = []

    for tag, (family, start, date_field, drugs, ind_set) in cohorts.items():
        pool = [to_slim(r, family) for r in index_records if family in r["families"] and in_window(r, start, end, date_field)]
        for drug in drugs:
            subset = [r for r in pool if mod.record_matches_drug(r, drug)]
            aligned = [
                r for r in subset
                if mod.record_matches_indication(r, drug, ind_set, "report_level_indication")
            ]
            n_misaligned = len(subset) - len(aligned)
            align_frac = round(len(aligned) / len(subset), 6) if subset else float("nan")
            stored[(tag, drug)] = aligned

            years: dict[str, int] = {}
            qcounts: dict[str, int] = {}
            matched_terms: set[str] = set()
            for r in aligned:
                years[r["receivedate"][:4]] = years.get(r["receivedate"][:4], 0) + 1
                qcounts[r["quarter"]] = qcounts.get(r["quarter"], 0) + 1
                for d in r["patient"]["drug"]:
                    ni = mod.norm_ind(d.get("drugindication"))
                    if ni in ind_set:
                        matched_terms.add(ni)

            stratum_rows.append(
                {
                    "cohort": tag,
                    "family": family,
                    "drug": drug,
                    "n_reports_report_level": len(aligned),
                    "n_reports_drug_entry": sum(1 for r in aligned if mod.record_matches_indication(r, drug, ind_set, "drug_entry_indication")),
                    "n_reports_primary_suspect": sum(1 for r in aligned if mod.record_matches_indication(r, drug, ind_set, "drug_entry_suspect_char1")),
                    "window_start": start,
                    "window_end": end,
                    "year_counts": str(dict(sorted(years.items()))),
                    "data_source": "FAERS ASCII 2024Q3-2026Q3",
                }
            )
            align_rows.append(
                {
                    "cohort": tag,
                    "drug": drug,
                    "n_reports": len(aligned),
                    "n_misaligned": n_misaligned,
                    "alignment_fraction": align_frac,
                    "window_start": start,
                    "window_end": end,
                    "indication_terms": " | ".join(sorted(matched_terms)) or family,
                }
            )
            if tag in ("MG_2024Q3", "CIDP_2024Q3") and drug not in ("FCRN_CLASS", "C5_CLASS"):
                ps_recs = [r for r in aligned if mod.record_matches_indication(r, drug, ind_set, "drug_entry_suspect_char1")]
                demo_rows.append(summarize_demographics(ps_recs, f"{tag}_{drug}_global", tag, drug, "primary_suspect_global"))
                ps_us = [r for r in ps_recs if str(r.get("occurcountry", "")).upper() == "US"]
                demo_rows.append(summarize_demographics(ps_us, f"{tag}_{drug}_US", tag, drug, "primary_suspect_US_only"))
                for q in QUARTERS:
                    qtrend_rows.append(
                        {
                            "cohort": tag,
                            "family": family,
                            "drug": drug,
                            "quarter": q,
                            "n_reports_report_level": qcounts.get(q, 0),
                            "n_reports_primary_suspect": sum(1 for r in ps_recs if r["quarter"] == q),
                        }
                    )

    # Disjoint active-comparator head-to-head comparisons
    comparisons = [
        ("MG_roz_vs_efg", "MG_2024Q3", "ROZANOLIXIZUMAB", "EFGARTIGIMOD", "MG 2024Q3-2026Q3: Rozanolixizumab vs Efgartigimod", mod.MG_INDICATIONS),
        ("MG_nipo_vs_efg", "MG_20250429", "NIPOCALIMAB", "EFGARTIGIMOD", "MG post-IMAAVY (>=2025-04-29): Nipocalimab vs Efgartigimod", mod.MG_INDICATIONS),
        ("MG_nipo_vs_roz", "MG_20250429", "NIPOCALIMAB", "ROZANOLIXIZUMAB", "MG post-IMAAVY (>=2025-04-29): Nipocalimab vs Rozanolixizumab", mod.MG_INDICATIONS),
        ("MG_nipo_vs_rav", "MG_20250429", "NIPOCALIMAB", "RAVULIZUMAB", "MG post-IMAAVY (fda_dt >=2025-04-29): Nipocalimab vs Ravulizumab", mod.MG_INDICATIONS),
        ("MG_nipo_vs_c5", "MG_20250429", "NIPOCALIMAB", "C5_CLASS", "MG post-IMAAVY (fda_dt >=2025-04-29): Nipocalimab vs Pooled C5 Class", mod.MG_INDICATIONS),
        ("MG_nipo_vs_efg_init_sens", "MG_20250429_init", "NIPOCALIMAB", "EFGARTIGIMOD", "MG post-IMAAVY (init_fda_dt >=2025-04-29 sens.): Nipocalimab vs Efgartigimod", mod.MG_INDICATIONS),
        ("MG_nipo_vs_roz_init_sens", "MG_20250429_init", "NIPOCALIMAB", "ROZANOLIXIZUMAB", "MG post-IMAAVY (init_fda_dt >=2025-04-29 sens.): Nipocalimab vs Rozanolixizumab", mod.MG_INDICATIONS),
        ("MG_nipo_vs_rav_init_sens", "MG_20250429_init", "NIPOCALIMAB", "RAVULIZUMAB", "MG post-IMAAVY (init_fda_dt >=2025-04-29 sens.): Nipocalimab vs Ravulizumab", mod.MG_INDICATIONS),
        ("MG_nipo_vs_c5_init_sens", "MG_20250429_init", "NIPOCALIMAB", "C5_CLASS", "MG post-IMAAVY (init_fda_dt >=2025-04-29 sens.): Nipocalimab vs Pooled C5 Class", mod.MG_INDICATIONS),
        ("MG_fcrn_vs_c5", "MG_2024Q3", "FCRN_CLASS", "C5_CLASS", "MG 2024Q3-2026Q3: Pooled FcRn Class vs Pooled C5 Class", mod.MG_INDICATIONS),
        ("MG_efg_vs_rav", "MG_2024Q3", "EFGARTIGIMOD", "RAVULIZUMAB", "MG 2024Q3-2026Q3: Efgartigimod vs Ravulizumab", mod.MG_INDICATIONS),
        ("MG_efg_vs_ecu", "MG_2024Q3", "EFGARTIGIMOD", "ECULIZUMAB", "MG 2024Q3-2026Q3: Efgartigimod vs Eculizumab", mod.MG_INDICATIONS),
        ("MG_efg_vs_zilu", "MG_2024Q3", "EFGARTIGIMOD", "ZILUCOPLAN", "MG 2024Q3-2026Q3: Efgartigimod vs Zilucoplan", mod.MG_INDICATIONS),
        ("MG_roz_vs_rav", "MG_2024Q3", "ROZANOLIXIZUMAB", "RAVULIZUMAB", "MG 2024Q3-2026Q3: Rozanolixizumab vs Ravulizumab", mod.MG_INDICATIONS),
        ("MG_roz_vs_zilu", "MG_2024Q3", "ROZANOLIXIZUMAB", "ZILUCOPLAN", "MG 2024Q3-2026Q3: Rozanolixizumab vs Zilucoplan", mod.MG_INDICATIONS),
        ("MG_zilu_vs_rav", "MG_2024Q3", "ZILUCOPLAN", "RAVULIZUMAB", "MG 2024Q3-2026Q3: Zilucoplan vs Ravulizumab", mod.MG_INDICATIONS),
    ]

    endpoint_rows: list[dict[str, Any]] = []
    sens_audit_rows: list[dict[str, Any]] = []
    dur_rows: list[dict[str, Any]] = []
    suspect_pairs: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], str, str, str]] = {}

    for cid, tag, drug_a, drug_b, stratum_label, ind_set in comparisons:
        rec_a, rec_b, n_shared = mod.drop_overlap(stored[(tag, drug_a)], stored[(tag, drug_b)])
        win = f"{cohorts[tag][1]}-{end}"
        sens_audit_rows.append(
            {
                "comparison_id": cid,
                "cohort_window": win,
                "drug_a": drug_a,
                "drug_b": drug_b,
                "n_shared_caseids_excluded": n_shared,
                "n_a_disjoint": len(rec_a),
                "n_b_disjoint": len(rec_b),
                "weber_and_bias_note": (
                    "Official FAERS ASCII 2024Q3-2026Q3 (FDA DELETE applied + latest caseversion); "
                    "launch-year Weber effect applies to nipocalimab (approved 2025-04-29), zilucoplan (2023-10), and rozanolixizumab (2023-06)"
                ),
            }
        )
        for tier in ("report_level_indication", "drug_entry_indication", "drug_entry_suspect_char1"):
            fa = [r for r in rec_a if mod.record_matches_indication(r, drug_a, ind_set, tier)]
            fb = [r for r in rec_b if mod.record_matches_indication(r, drug_b, ind_set, tier)]
            endpoint_rows.extend(mod.run_pairwise_endpoints(cid, stratum_label, drug_a, drug_b, fa, fb, tier, win))
            if tier == "drug_entry_suspect_char1":
                suspect_pairs[cid] = (fa, fb, drug_a, drug_b, win)

        for dname, recs in ((drug_a, rec_a), (drug_b, rec_b)):
            if dname not in ("FCRN_CLASS", "C5_CLASS"):
                dur = mod.compute_duration_summary(recs, dname)
                dur_rows.append(
                    {
                        "comparison_id": cid,
                        "drug": dname,
                        **dur,
                        "duration_definition": "median start-to-stop/receipt duration from FAERS THER START_DT/END_DT or DEMO FDA_DT (n with dates / n reports; not clinical time-to-onset)",
                    }
                )

    # Cross-indication CIDP vs MG sensitivity for Efgartigimod (disjoint caseids!)
    cidp_efg_raw = stored[("CIDP_2024Q3", "EFGARTIGIMOD")]
    mg_efg_raw = stored[("MG_2024Q3", "EFGARTIGIMOD")]
    cidp_efg, mg_efg, n_shared_cidp = mod.drop_overlap(cidp_efg_raw, mg_efg_raw)
    win_full = f"{FULL_START}-{end}"
    sens_audit_rows.append(
        {
            "comparison_id": "CIDP_vs_MG_efg",
            "cohort_window": win_full,
            "drug_a": "EFGARTIGIMOD_CIDP",
            "drug_b": "EFGARTIGIMOD_MG",
            "n_shared_caseids_excluded": n_shared_cidp,
            "n_a_disjoint": len(cidp_efg),
            "n_b_disjoint": len(mg_efg),
            "weber_and_bias_note": "Cross-indication sensitivity: efgartigimod in CIDP (FDA approved 2024-06-21) vs MG; overlapping MG+CIDP caseids excluded",
        }
    )
    for tier in ("report_level_indication", "drug_entry_indication", "drug_entry_suspect_char1"):
        fa = [r for r in cidp_efg if mod.record_matches_indication(r, "EFGARTIGIMOD", mod.CIDP_INDICATIONS, tier)]
        fb = [r for r in mg_efg if mod.record_matches_indication(r, "EFGARTIGIMOD", mod.MG_INDICATIONS, tier)]
        endpoint_rows.extend(
            mod.run_pairwise_endpoints(
                "CIDP_vs_MG_efg",
                "Cross-indication sensitivity: Efgartigimod CIDP vs MG",
                "EFGARTIGIMOD_CIDP",
                "EFGARTIGIMOD_MG",
                fa,
                fb,
                tier,
                win_full,
            )
        )
        if tier == "drug_entry_suspect_char1":
            suspect_pairs["CIDP_vs_MG_efg"] = (fa, fb, "EFGARTIGIMOD_CIDP", "EFGARTIGIMOD_MG", win_full)

    # Pre-specified sensitivity strata (US-only, age >=60 yr, serious-only) at primary-suspect tier
    def _is_us(r: dict[str, Any]) -> bool:
        return str(r.get("occurcountry", "")).upper() == "US"

    def _is_serious(r: dict[str, Any]) -> bool:
        return str(r.get("serious", "")).strip() == "1"

    def _age_ge60(r: dict[str, Any]) -> bool:
        ay = mod.age_in_years(r)
        return ay is not None and ay >= 60.0

    sens_specs = [
        ("MG_roz_vs_efg", "MG_roz_vs_efg_US_sens", "MG Rozanolixizumab vs Efgartigimod (US-only sensitivity)", _is_us),
        ("MG_roz_vs_efg", "MG_roz_vs_efg_age60_sens", "MG Rozanolixizumab vs Efgartigimod (age >=60 yr sensitivity)", _age_ge60),
        ("MG_roz_vs_efg", "MG_roz_vs_efg_serious_sens", "MG Rozanolixizumab vs Efgartigimod (serious-only sensitivity)", _is_serious),
        ("MG_nipo_vs_efg", "MG_nipo_vs_efg_US_sens", "MG Nipocalimab vs Efgartigimod (US-only sensitivity)", _is_us),
        ("MG_nipo_vs_efg", "MG_nipo_vs_efg_age60_sens", "MG Nipocalimab vs Efgartigimod (age >=60 yr sensitivity)", _age_ge60),
        ("MG_nipo_vs_efg", "MG_nipo_vs_efg_serious_sens", "MG Nipocalimab vs Efgartigimod (serious-only sensitivity)", _is_serious),
        ("MG_nipo_vs_roz", "MG_nipo_vs_roz_US_sens", "MG Nipocalimab vs Rozanolixizumab (US-only sensitivity)", _is_us),
        ("MG_nipo_vs_roz", "MG_nipo_vs_roz_serious_sens", "MG Nipocalimab vs Rozanolixizumab (serious-only sensitivity)", _is_serious),
        ("MG_fcrn_vs_c5", "MG_fcrn_vs_c5_US_sens", "MG Pooled FcRn vs Pooled C5 (US-only sensitivity)", _is_us),
        ("MG_fcrn_vs_c5", "MG_fcrn_vs_c5_age60_sens", "MG Pooled FcRn vs Pooled C5 (age >=60 yr sensitivity)", _age_ge60),
        ("MG_fcrn_vs_c5", "MG_fcrn_vs_c5_serious_sens", "MG Pooled FcRn vs Pooled C5 (serious-only sensitivity)", _is_serious),
        ("MG_efg_vs_rav", "MG_efg_vs_rav_US_sens", "MG Efgartigimod vs Ravulizumab (US-only sensitivity)", _is_us),
        ("MG_efg_vs_rav", "MG_efg_vs_rav_age60_sens", "MG Efgartigimod vs Ravulizumab (age >=60 yr sensitivity)", _age_ge60),
        ("MG_efg_vs_rav", "MG_efg_vs_rav_serious_sens", "MG Efgartigimod vs Ravulizumab (serious-only sensitivity)", _is_serious),
        ("MG_roz_vs_rav", "MG_roz_vs_rav_US_sens", "MG Rozanolixizumab vs Ravulizumab (US-only sensitivity)", _is_us),
        ("MG_roz_vs_rav", "MG_roz_vs_rav_serious_sens", "MG Rozanolixizumab vs Ravulizumab (serious-only sensitivity)", _is_serious),
        ("CIDP_vs_MG_efg", "CIDP_vs_MG_efg_US_sens", "Efgartigimod CIDP vs MG (US-only sensitivity)", _is_us),
        ("CIDP_vs_MG_efg", "CIDP_vs_MG_efg_serious_sens", "Efgartigimod CIDP vs MG (serious-only sensitivity)", _is_serious),
    ]
    for src_cid, out_cid, label, pred in sens_specs:
        fa, fb, da, db, win = suspect_pairs[src_cid]
        sa = [r for r in fa if pred(r)]
        sb = [r for r in fb if pred(r)]
        endpoint_rows.extend(mod.run_pairwise_endpoints(out_cid, label, da, db, sa, sb, "drug_entry_suspect_char1", win))

    # Also log aseptic meningitis demographic profile for rozanolixizumab vs efgartigimod
    fa_re, fb_re, _, _, _ = suspect_pairs["MG_roz_vs_efg"]
    ep_am = mod.ENDPOINT_BY_ID["aseptic_meningitis_pt"]
    am_roz = [r for r in fa_re if mod.record_matches_endpoint(r, ep_am)]
    am_efg = [r for r in fb_re if mod.record_matches_endpoint(r, ep_am)]
    demo_rows.append(summarize_demographics(am_roz, "MG_ROZ_aseptic_meningitis", "MG_2024Q3", "ROZANOLIXIZUMAB", "aseptic_meningitis_cases"))
    demo_rows.append(summarize_demographics(am_efg, "MG_EFG_aseptic_meningitis", "MG_2024Q3", "EFGARTIGIMOD", "aseptic_meningitis_cases"))

    # Audit ALL albumin-related MG FcRn reports (broad PT scan across tiers) & IVIg co-reporting in aseptic meningitis
    broad_alb_pts = {"HYPOALBUMINAEMIA", "BLOOD ALBUMIN DECREASED", "BLOOD ALBUMIN ABNORMAL", "HYPERALBUMINAEMIA", "BLOOD ALBUMIN INCREASED"}
    ivig_tokens = ("IMMUNOGLOBULIN", "IVIG", "GAMUNEX", "PRIVIGEN", "GAMMAGARD", "OCTAGAM", "PANZYGA", "HIZENTRA", "HYQVIA", "FLEBOGAMMA")
    alb_rows: list[dict[str, Any]] = []
    for dname in ("EFGARTIGIMOD", "ROZANOLIXIZUMAB", "NIPOCALIMAB"):
        for r in stored[("MG_2024Q3", dname)]:
            r_pts = sorted({mod.norm_ind(x.get("reactionmeddrapt")) for x in (r["patient"]["reaction"] or [])} & broad_alb_pts)
            if r_pts:
                is_ps = mod.record_matches_indication(r, dname, mod.MG_INDICATIONS, "drug_entry_suspect_char1")
                alb_rows.append(
                    {
                        "caseid": r["safetyreportid"],
                        "fda_dt": r["receivedate"],
                        "drug": dname,
                        "primary_suspect_mg_tier": is_ps,
                        "albumin_pts": "; ".join(r_pts),
                        "country": r.get("occurcountry", ""),
                        "occp_cod": r.get("occp_cod", ""),
                    }
                )
    pd.DataFrame(alb_rows).to_csv(RESULTS / "faers_albumin_broad_audit.csv", index=False)

    # Check IVIg co-reporting in aseptic meningitis cases for ROZ, NIPO, RAV
    am_roz_ivig = sum(1 for r in am_roz if mod.record_has_codrug(r, ivig_tokens))
    fa_ne, _, _, _, _ = suspect_pairs["MG_nipo_vs_efg"]
    am_nipo = [r for r in fa_ne if mod.record_matches_endpoint(r, ep_am)]
    am_nipo_ivig = sum(1 for r in am_nipo if mod.record_has_codrug(r, ivig_tokens))
    _, fb_er, _, _, _ = suspect_pairs["MG_efg_vs_rav"]
    am_rav = [r for r in fb_er if mod.record_matches_endpoint(r, ep_am)]
    am_rav_ivig = sum(1 for r in am_rav if mod.record_has_codrug(r, ivig_tokens))

    # Count pre-2025-04-29 historical follow-up cases removed by init_fda_dt >= 20250429 sensitivity
    rav_fda_ps = sum(1 for r in stored[("MG_20250429", "RAVULIZUMAB")] if mod.record_matches_indication(r, "RAVULIZUMAB", mod.MG_INDICATIONS, "drug_entry_suspect_char1"))
    rav_init_ps = sum(1 for r in stored[("MG_20250429_init", "RAVULIZUMAB")] if mod.record_matches_indication(r, "RAVULIZUMAB", mod.MG_INDICATIONS, "drug_entry_suspect_char1"))
    c5_fda_ps = sum(1 for r in stored[("MG_20250429", "C5_CLASS")] if mod.record_matches_indication(r, "C5_CLASS", mod.MG_INDICATIONS, "drug_entry_suspect_char1"))
    c5_init_ps = sum(1 for r in stored[("MG_20250429_init", "C5_CLASS")] if mod.record_matches_indication(r, "C5_CLASS", mod.MG_INDICATIONS, "drug_entry_suspect_char1"))

    df_ep = mod.bh_adjust_endpoints(pd.DataFrame(endpoint_rows))
    df_ep.to_csv(RESULTS / "faers_head_to_head_endpoints.csv", index=False)
    pd.DataFrame(stratum_rows).to_csv(RESULTS / "faers_stratum_summary.csv", index=False)
    pd.DataFrame(align_rows).to_csv(RESULTS / "faers_query_alignment.csv", index=False)
    pd.DataFrame(sens_audit_rows).to_csv(RESULTS / "faers_sensitivity_audit.csv", index=False)
    pd.DataFrame(dur_rows).drop_duplicates(subset=["comparison_id", "drug"]).to_csv(RESULTS / "faers_duration_summary.csv", index=False)
    pd.DataFrame(demo_rows).to_csv(RESULTS / "faers_cohort_demographics.csv", index=False)
    pd.DataFrame(qtrend_rows).to_csv(RESULTS / "faers_quarterly_trend.csv", index=False)

    # 3. Indication-Restricted Co-Therapy DDI Forensics (MG, 2024Q3-2026Q3)
    mg_all_pool = [to_slim(r, "MG") for r in records if "MG" in r["families"] and in_window(r, FULL_START, end)]
    ddi_rows: list[dict[str, Any]] = []
    for sc in mod.DDI_SCENARIOS:
        ep = mod.ENDPOINT_BY_ID[sc["event_id"]]
        raw_exposed, exposed, index_only, bg_pool = [], [], [], []
        for r in mg_all_pool:
            has_idx = mod.record_matches_drug(r, sc["index_drug"])
            has_co = mod.record_has_codrug(r, sc["codrug_generics"])
            if has_idx and has_co:
                raw_exposed.append(r)
                if mod.record_matches_indication(r, sc["index_drug"], mod.MG_INDICATIONS, "report_level_indication"):
                    exposed.append(r)
            elif has_idx and not has_co:
                if mod.record_matches_indication(r, sc["index_drug"], mod.MG_INDICATIONS, "report_level_indication"):
                    index_only.append(r)
            elif (not has_idx) and has_co:
                bg_pool.append(r)

        a_ev = sum(1 for r in exposed if mod.record_matches_endpoint(r, ep))
        c_ev = sum(1 for r in index_only if mod.record_matches_endpoint(r, ep))
        bg_ev = sum(1 for r in bg_pool if mod.record_matches_endpoint(r, ep))
        res = mod.safe_fisher_2x2(a_ev, len(exposed) - a_ev, c_ev, len(index_only) - c_ev)
        cl = mod.deduplicate_patient_clusters(exposed, ep)
        q_align = round(len(exposed) / len(raw_exposed), 6) if raw_exposed else float("nan")

        ddi_rows.append(
            {
                "ddi_id": sc["ddi_id"],
                "index_drug": sc["index_drug"],
                "codrug_label": sc["codrug_label"],
                "event_id": sc["event_id"],
                "event_label": ep["label"],
                "negative_control": sc["negative_control"],
                "label_anchor": sc["label_anchor"],
                "window_start": FULL_START,
                "window_end": end,
                "indication_family": "MG",
                "n_exposed": len(exposed),
                "n_exposed_events": a_ev,
                "exposed_pct": round(100.0 * a_ev / len(exposed), 3) if exposed else float("nan"),
                "n_index_without_codrug": len(index_only),
                "n_index_without_codrug_events": c_ev,
                "index_only_pct": round(100.0 * c_ev / len(index_only), 3) if index_only else float("nan"),
                "or_reported": res["or_reported"],
                "ci95_low": res["ci95_low"],
                "ci95_high": res["ci95_high"],
                "fisher_p": res["fisher_p"],
                "or_method": res["or_method"],
                "proportion_ratio": res["proportion_ratio"],
                "query_alignment_fraction": q_align,
                "background_codrug_without_index_events": bg_ev,
                "background_codrug_without_index_total": len(bg_pool),
                "background_pct": round(100.0 * bg_ev / len(bg_pool), 3) if bg_pool else float("nan"),
                "cluster_n": cl["n_clusters"],
                "cluster_event_n": cl["a_clusters"],
                "cluster_n_collapsed": cl["n_collapsed"],
                "cluster_max_size": cl["max_cluster_size"],
                "cluster_note": (
                    "Heuristic union-find on deduplicated exposed-arm FAERS caseids: links same-country pairs if "
                    "(same age+unit+sex and (Jaccard>=0.40 or shared_PTs>=5)) OR (Jaccard>=0.70 with >=3 PTs each); "
                    "disclosed transparently as an upper bound susceptible to transitive chaining in dense MG cohorts."
                ),
                "data_source": "FAERS ASCII 2024Q3-2026Q3",
            }
        )

    df_ddi = pd.DataFrame(ddi_rows)
    mask = df_ddi["fisher_p"].notna() & np.isfinite(df_ddi["fisher_p"].astype(float))
    df_ddi["fdr_bh"] = np.nan
    if mask.sum() > 0:
        _, qvals, _, _ = multipletests(df_ddi.loc[mask, "fisher_p"].astype(float), method="fdr_bh")
        df_ddi.loc[mask, "fdr_bh"] = qvals
    df_ddi.to_csv(RESULTS / "faers_ddi_forensics.csv", index=False)

    summary = {
        "data_source": "Official FDA FAERS ASCII quarterly extracts (2024Q3-2026Q3)",
        "extract_max_fda_dt": end,
        "imaavy_window_start": IMAAVY_START,
        "n_deleted_primaryids_excluded": int(n_deleted),
        "n_dedup_mg_cidp_pool_all_dates": int(len(records)),
        "n_index_biologic_cases_all_dates": int(len(index_records)),
        "n_endpoint_rows": int(len(df_ep)),
        "n_ddi_scenarios": int(len(df_ddi)),
        "n_demographic_profiles": int(len(demo_rows)),
        "n_broad_albumin_fcrn_mg_reports": int(len(alb_rows)),
        "am_roz_ps_ivig_coreported": f"{am_roz_ivig}/{len(am_roz)}",
        "am_nipo_ps_ivig_coreported": f"{am_nipo_ivig}/{len(am_nipo)}",
        "am_rav_ps_ivig_coreported": f"{am_rav_ivig}/{len(am_rav)}",
        "post_imaavy_rav_ps_fda_dt": int(rav_fda_ps),
        "post_imaavy_rav_ps_init_fda_dt": int(rav_init_ps),
        "post_imaavy_c5_ps_fda_dt": int(c5_fda_ps),
        "post_imaavy_c5_ps_init_fda_dt": int(c5_init_ps),
        "serious_definition": "Any FAERS outcome code DE, LT, HO, DS, CA, RI, or OT",
        "suspect_definition": "role_cod PS mapped to drugcharacterization 1",
    }
    (RESULTS / "faers_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== FAERS STRATUM SUMMARY ===")
    print(pd.DataFrame(stratum_rows)[["cohort", "drug", "n_reports_report_level", "n_reports_primary_suspect"]].to_string(index=False))

    print("\n=== KEY HEAD-TO-HEAD PRIMARY-SUSPECT HIGHLIGHTS ===")
    ps = df_ep[df_ep["indication_tier"] == "drug_entry_suspect_char1"]
    for cid in ["MG_roz_vs_efg", "MG_nipo_vs_efg", "MG_nipo_vs_roz", "MG_fcrn_vs_c5", "MG_efg_vs_rav", "CIDP_vs_MG_efg"]:
        sub = ps[(ps["comparison_id"] == cid) & (ps["fisher_p"] < 0.05)].sort_values("fisher_p")
        print(f"\n--- {cid} (p<0.05: {len(sub)}) ---")
        if len(sub):
            print(sub[["endpoint_id", "n_a_events", "n_a_total", "pct_a", "n_b_events", "n_b_total", "pct_b", "or_reported", "ci95_low", "ci95_high", "fisher_p", "fdr_bh"]].head(10).to_string(index=False))

    print("\n=== CO-THERAPY DDI FORENSICS ===")
    print(df_ddi[["ddi_id", "negative_control", "n_exposed", "n_exposed_events", "exposed_pct", "n_index_without_codrug", "n_index_without_codrug_events", "or_reported", "ci95_low", "ci95_high", "fisher_p", "fdr_bh"]].to_string(index=False))


def main() -> None:
    print("=== 1. Auditing 2026 DailyMed SPL Prescribing Information ===", flush=True)
    audit_dailymed_labels()
    print("\n=== 2. Parsing Official FDA FAERS ASCII 2024Q3-2026Q3 ===", flush=True)
    records, max_dt, n_deleted = load_faers_quarters()
    print(f"Loaded {len(records)} deduplicated MG/CIDP cases (excluded {n_deleted} FDA DELETE records; max fda_dt={max_dt})", flush=True)
    analyze_faers(records, max_dt, n_deleted)


if __name__ == "__main__":
    main()
