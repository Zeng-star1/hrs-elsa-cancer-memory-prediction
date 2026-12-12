r"""Generate a complete item-by-item TRIPOD+AI (BMJ 2024;385:e078378) Reporting Checklist
mapped directly to the revised manuscript and Supplementary Material on F: drive.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from rev_common import MANUSCRIPT_DIR

TITLE = (
    "How Much Prior Cognitive History Is Needed to Predict Future Memory in Older Adults "
    "Reporting Cancer? A Cross-National HRS–ELSA Study With a Matched Non-Cancer Comparator"
)

TRIPOD_AI_ITEMS = [
    ("Title", "1", "Identify the study as developing or evaluating the performance of a multivariable prediction model, the target population, and the outcome to be predicted.", "Title Page (p. 1)"),
    ("Abstract", "2", "See TRIPOD+AI for Abstracts checklist (objectives, data sources, eligibility, predictors, outcomes, analysis, results with uncertainty, conclusions).", "Abstract (p. 1, 5 structured headings, ≤250 words)"),
    ("Introduction: Background", "3a", "Explain the healthcare context and rationale for developing or evaluating the prediction model, including references to existing models.", "Section 1 (Background)"),
    ("Introduction: Background", "3b", "Describe the target population and the intended use of the prediction model.", "Section 1 (Background) & Section 2.1"),
    ("Introduction: Objectives", "3c", "Specify the study objectives, including whether the study describes development and/or validation and incremental value.", "Section 1 (Background, final paragraph)"),
    ("Methods: Data", "4a", "Describe the sources of data separately for development and evaluation datasets, including key study dates and follow-up.", "Section 2.1; Supplementary Methods S1 & S12"),
    ("Methods: Data", "4b", "Specify dates of data collection, start and end of accrual, and follow-up.", "Section 2.1 (HRS waves 6–15 [2002–2020]; ELSA waves 1–10 [2002–2023]); Table S12"),
    ("Methods: Participants", "5a", "Specify key elements of the study setting (e.g., community-based aging cohorts), including eligibility criteria.", "Section 2.1; Supplementary Methods S1, S10, S12"),
    ("Methods: Participants", "5b", "Describe eligibility criteria for participants (primary ≥2-record cancer cohort, expanded ≥1-record E3 cohort, and 2:1 risk-set matched non-cancer comparator).", "Section 2.1–2.2; Table S9; Table S18"),
    ("Methods: Participants", "5c", "Give details of any treatments received, if relevant, and note unavailable clinical cancer-treatment data.", "Section 2.1 & Section 6 (Limitations)"),
    ("Methods: Data preparation", "6", "Describe any data preprocessing and quality checking, including harmonization across cohorts and exclusion of proxy/disputed reports.", "Section 2.1–2.3; Supplementary Methods S2"),
    ("Methods: Outcome", "7", "Clearly define the outcome predicted (0–20 direct word recall at next wave; secondary ≥2-point decline), including how and when assessed.", "Section 2.1 & 2.5; Supplementary Table S7"),
    ("Methods: Predictors", "8a", "Specify all predictors across nested layers (L0, L1, L2, L3), how and when measured, and strict pre-landmark temporal construction.", "Section 2.2; Supplementary Methods S2 & S10"),
    ("Methods: Predictors", "8b", "Report any actions to blind assessment of predictors for the outcome and vice versa (strict temporal separation; zero look-ahead).", "Section 2.1–2.2; Supplementary Methods S1–S2, S12"),
    ("Methods: Sample size", "9", "Explain how the study size was arrived at, including formal sample-size planning calculations for development and external validation.", "Section 2.3; Supplementary Methods S9"),
    ("Methods: Missing data", "10", "Describe how missing data were handled (within-fold training-only median/mode imputation; ELSA-local and complete-case sensitivities; symmetric IPW for unobserved outcomes).", "Section 2.3–2.4; Supplementary Methods S2.3, S6, S11; Figure S2"),
    ("Methods: Analytical methods", "11a", "Describe the type of prediction models (OLS, Elastic Net, XGBoost; binary Elastic Net & XGBoost) and model-building procedures.", "Section 2.3 & 2.5; Supplementary Methods S3"),
    ("Methods: Analytical methods", "11b", "Specify hyperparameter tuning, internal validation (2,000×1,000 two-stage optimism-corrected OLS bootstrap; 3×5 nested CV), and locked external evaluation without recalibration.", "Section 2.3; Supplementary Methods S3–S4"),
    ("Methods: Analytical methods", "11c", "Specify all performance measures (RMSE, MAE, R², CITL, calibration slope; AUROC, AP, Brier, DCA) and paired/clustered bootstrap uncertainty methods.", "Section 2.3–2.5; Supplementary Methods S4–S5, S11–S12"),
    ("Methods: Analytical methods", "11d", "Distinguish prespecified primary analyses from post-initial-result extension analyses (four-layer decomposition, E3, matched non-cancer comparator, symmetric IPW).", "Section 2.2–2.4; Supplementary Methods S10–S12"),
    ("Methods: Class imbalance / Fairness", "12", "Describe handling of class imbalance (none artificially resampled; natural prevalence reported) and subgroup/applicability equity (excluded 1-record-only subgroup audit).", "Section 2.2 & 3.1; Figure 1; Table 1; Table S18"),
    ("Methods: Model updating", "13", "Specify that locked HRS models were evaluated in ELSA without recalibration or updating.", "Section 2.3–2.4"),
    ("Methods: Open science", "14a", "Provide details of funding source and role of funders.", "Funding statement (p. after Conclusion)"),
    ("Methods: Open science", "14b", "Provide details of ethical approval and informed consent.", "Ethics Approval Statement"),
    ("Methods: Open science", "14c", "Provide details of protocol/SAP locking (original Phase 0 protocol and extension SAP) and deviations.", "Section 2.2–2.4; Supplementary Methods S8 & S10"),
    ("Methods: Open science", "14d", "Provide details of data access (HRS Data Portal; UK Data Service SN 5050) and public reproducible code archive (MIT license).", "Data and Code Availability; Supplementary Methods S8"),
    ("Methods: Patient/public involvement", "15", "State that this secondary analysis of existing cohort data did not include direct patient or public involvement.", "Section 2.1 / Ethics Statement"),
    ("Results: Participants", "16a", "Describe the flow of participants through the study, including eligible, observed, unobserved categories, E3 expansion, and matched non-cancer flow.", "Section 3.1; Figure 1; Table S9; Table S18"),
    ("Results: Participants", "16b", "Report participant characteristics across development, external, excluded 1-record-only, and matched non-cancer cohorts, with missingness.", "Section 3.1; Table 1; Table S4; Table S24"),
    ("Results: Model development", "17", "Specify final locked model hyperparameters, OLS regression equations (L0–L3), and HRS training imputation rules.", "Supplementary Methods S2.3, S3; Table S25"),
    ("Results: Model performance", "18a", "Report overall and paired incremental performance metrics with 95% confidence intervals across internal and external cohorts.", "Section 3.2–3.4; Table 2; Figure 2; Figure 3; Tables S1–S2, S15–S17, S21"),
    ("Results: Model performance", "18b", "Report calibration (CITL, calibration slope, binned calibration plots) and clinical utility (DCA for secondary decline).", "Section 3.4; Supplementary Figures S1, S3, S4; Table S3, S6"),
    ("Results: Sensitivity & subgroup", "18c", "Report sensitivity analyses (E3, missing-data strategies, symmetric IPW-M0/IPW-L3 with bootstrap CIs, disjoint overlap exclusion, n=961 training-size matching).", "Section 3.2–3.4; Table 2; Tables S18–S24; Figures S2 & S4"),
    ("Discussion: Interpretation", "19a", "Give an overall cautious interpretation of results considering primary vs exploratory hierarchy, uncertainty, and consistency with prior literature.", "Section 4 (Discussion)"),
    ("Discussion: Limitations", "19b", "Discuss limitations including self-reported cancer, missing treatment/stage, ~30% outcome non-observation, differential comparator follow-up, single cognitive domain, and sample-size precision.", "Section 6 (Limitations)"),
    ("Discussion: Usability & implications", "19c", "Discuss clinical usability, applicability trade-offs, and implications for geriatric oncology cognitive monitoring and future research.", "Section 5 (Implications) & Section 7 (Conclusion)"),
]


def build_checklist():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(9.5)
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)

    p = doc.add_paragraph()
    r = p.add_run("TRIPOD+AI Reporting Checklist")
    r.bold = True
    r.font.size = Pt(14)
    r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    p2 = doc.add_paragraph()
    p2.paragraph_format.space_after = Pt(8)
    r2 = p2.add_run(
        f"Manuscript: {TITLE}\n"
        "Reference: Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting "
        "clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378."
    )
    r2.italic = True
    r2.font.size = Pt(9.0)

    headers = ["Section / Topic", "Item", "TRIPOD+AI Checklist Item", "Reported Location"]
    tbl = doc.add_table(rows=1 + len(TRIPOD_AI_ITEMS), cols=4)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [Inches(1.25), Inches(0.45), Inches(3.55), Inches(1.75)]
    thin = {"val": "single", "sz": "4", "color": "CCCCCC"}
    thick = {"val": "single", "sz": "10", "color": "1B365D"}

    def _bdr(cell, top=thin, bottom=thin, left=thin, right=thin):
        tcPr = cell._tc.get_or_add_tcPr()
        tb = OxmlElement("w:tcBorders")
        for edge, sp in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
            el = OxmlElement(f"w:{edge}")
            for k, v in sp.items():
                el.set(qn(f"w:{k}"), str(v))
            tb.append(el)
        tcPr.append(tb)

    for j, h in enumerate(headers):
        c = tbl.rows[0].cells[j]
        c.width = widths[j]
        c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="EDF2F8"/>'))
        _bdr(c, top=thick, bottom=thick)
        pr = c.paragraphs[0]
        pr.paragraph_format.space_before = Pt(2)
        pr.paragraph_format.space_after = Pt(2)
        rr = pr.add_run(h)
        rr.bold = True
        rr.font.size = Pt(8.5)

    for i, row in enumerate(TRIPOD_AI_ITEMS):
        for j, val in enumerate(row):
            c = tbl.rows[i + 1].cells[j]
            c.width = widths[j]
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _bdr(c, bottom=thick if i == len(TRIPOD_AI_ITEMS) - 1 else thin)
            pr = c.paragraphs[0]
            pr.paragraph_format.space_before = Pt(1.5)
            pr.paragraph_format.space_after = Pt(1.5)
            if j == 1:
                pr.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rr = pr.add_run(val)
            rr.font.size = Pt(8.2)

    out_path = MANUSCRIPT_DIR / "TRIPOD_AI_Checklist_20261211.docx"
    doc.save(str(out_path))
    print(f"Saved {out_path.name} ({len(TRIPOD_AI_ITEMS)} items)", flush=True)


if __name__ == "__main__":
    build_checklist()
