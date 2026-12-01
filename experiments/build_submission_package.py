"""
ARS Round 3 (v3.0) Submission Package Builder (n = 101 CAMELS-GB Catchments) using python-docx.
"""
from pathlib import Path
import csv
import re
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "submission_package"
PKG_DIR.mkdir(exist_ok=True)
FIG_DIR = ROOT / "figures"


def set_default_style(doc: Document, double_space: bool = True):
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11.5)
    style.paragraph_format.line_spacing = 1.5 if double_space else 1.15
    style.paragraph_format.space_after = Pt(6)
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)


def enable_line_numbers(doc: Document):
    for sec in doc.sections:
        lnNumType = OxmlElement("w:lnNumType")
        lnNumType.set(qn("w:countBy"), "1")
        lnNumType.set(qn("w:restart"), "continuous")
        sec._sectPr.append(lnNumType)


def add_table_from_rows(doc: Document, headers, rows, font_size=7.8):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = str(h)
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.name = "Times New Roman"
                r.font.size = Pt(font_size)
    for i, row in enumerate(rows, 1):
        for j, val in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.text = str(val)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(font_size)
    doc.add_paragraph()


def build_manuscript_docx():
    text = (ROOT / "manuscript" / "DMEHO_Climate_Research_Manuscript.md").read_text(encoding="utf-8")
    doc = Document()
    set_default_style(doc, double_space=True)
    enable_line_numbers(doc)

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue
        if line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=0)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
        elif line.startswith("| "):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            headers = [c.strip().replace("**", "") for c in tbl_lines[0].strip("|").split("|")]
            rows = [[c.strip().replace("**", "") for c in tl.strip("|").split("|")] for tl in tbl_lines[2:]]
            add_table_from_rows(doc, headers, rows, font_size=7.5)
            continue
        elif line.startswith("$$"):
            p = doc.add_paragraph(line.replace("$$", "").strip())
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.italic = True
                r.font.size = Pt(10.0)
        else:
            clean = re.sub(r"\*\*(.*?)\*\*", r"\1", line).replace("`", "")
            doc.add_paragraph(clean)
        i += 1

    doc.add_page_break()
    doc.add_heading("Figures (300 DPI)", level=1)
    for fn, cap in [
        ("Fig1_Framework_Flowchart.png", "Figure 1. Methodological architecture, OOD drought holdout protocol (n = 101), equal 3-seed baselines, and offline Penman-Monteith VPD sensitivity workflow."),
        ("Fig2_OOD_KGE_Aridity_Regimes.png", "Figure 2. (a) OOD daily streamflow KGE across all 101 catchments; (b) OOD catchment water-balance ET MAE vs. (P - Q) by climatic aridity regime."),
        ("Fig3_Monotonicity_Ablation_Surfaces.png", "Figure 3. Structural monotonicity ablation: UnconstrainedDiff (71.7% OOD violation at 1e-9; 61.7% at 1e-3) vs. DMEHO (0.0% violation across all 101 catchments)."),
        ("Fig4_Mechanism_Dominance_Curvature.png", "Figure 4. Analytical VPD Dominance Index D_VPD and second-order compound interaction curvature across 101 catchments."),
        ("Fig5_Counterfactual_VPD_Attribution.png", "Figure 5. Offline Penman-Monteith VPD sensitivity decomposition (aerodynamic demand amplification vs. effective VPD suppression) and net OOD drought runoff impact."),
    ]:
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(str(FIG_DIR / fn), width=Inches(6.2))
        p_cap = doc.add_paragraph(cap)
        for r in p_cap.runs:
            r.font.size = Pt(9.5)
            r.italic = True

    out_path = PKG_DIR / "DMEHO_Climate_Research_Manuscript.docx"
    doc.save(out_path)
    print(f"Saved {out_path}")


def build_supplementary_docx():
    doc = Document()
    set_default_style(doc, double_space=False)
    doc.add_heading("Supplementary Material — Table S1: Complete 101-Catchment v3.0 Audit Results (HY1986–HY2015, Equal 3-Seed Multi-Start)", level=1)
    cols = ["gauge_id", "aridity", "regime", "kge_soil", "kge_jarvis", "kge_gru", "kge_unc", "kge_dmeho",
            "et_wb_obs_yr", "et_jarvis_yr", "et_dmeho_yr", "viol_unc_1e3", "det_d_net", "det_j_net"]
    headers = ["Gauge", "AI", "Regime", "Soil", "Jarvis", "GRU3", "Unc", "DMEHO", "ET_WB", "ET_Jrv", "ET_DM", "UncV1e-3%", "dET_DM", "dET_Jrv"]
    with open(ROOT / "results" / "v3_101_comprehensive_results.csv", "r", encoding="utf-8") as f:
        rows = [[row[c] for c in cols] for row in csv.DictReader(f)]
    add_table_from_rows(doc, headers, rows, font_size=6.8)
    out_path = PKG_DIR / "Supplementary_Material_Table_S1.docx"
    doc.save(out_path)
    print(f"Saved {out_path}")


def build_cover_letter_docx():
    doc = Document()
    set_default_style(doc, double_space=False)
    doc.add_paragraph("1 December 2026")
    doc.add_paragraph("Prof. Mikhail Semenov & Prof. Nils Chr. Stenseth\nCo-Editors-in-Chief, Climate Research\nInter-Research Science Center")
    doc.add_paragraph("Dear Editors-in-Chief,")
    doc.add_paragraph(
        "Please consider my original Research Article entitled \"Structural Eco-Hydraulic Monotonicity Prevents Physical "
        "Inversion in Differentiable Drought Evapotranspiration and Runoff Modeling Across Great Britain\" for publication "
        "in Climate Research."
    )
    doc.add_paragraph(
        "Evaluating the complete cohort of 101 near-natural UK Benchmark Network catchments from CAMELS-GB (HY1986–HY2015) "
        "under extreme warm-dry out-of-distribution holdouts (mean anomalies +0.29 °C, +16.5% VPD, −18.5% precipitation) "
        "and equal 3-seed multi-start exact-adjoint calibration, this study demonstrates a critical methodological risk for "
        "climate-impact hydrology: unconstrained differentiable neural–physics hybrids violate basic eco-hydraulic monotonicity "
        "on 71.7% of unseen drought states (61.7% at a non-trivial 10⁻³ derivative threshold), and 100-fold stronger L2 "
        "regularization fails to cure this inversion (89.1% / 63.4%) while degrading ET closure. Structurally enforcing "
        "monotonicity via DMEHO eliminates physical inversion completely (0.0% violation; mass-balance error ≤ 1.02 × 10⁻¹⁰ mm) "
        "and attains the lowest OOD water-balance ET MAE in water-limited catchments (23.67 vs. 28.44 mm yr⁻¹ for soil-only "
        "physics and 29.74 mm yr⁻¹ for unconstrained hybrids), while explicitly accounting for storage-depletion and runoff-bias "
        "interactions. Side-by-side offline Penman–Monteith VPD sensitivity decompositions inside both DMEHO and classical Jarvis "
        "physics confirm that aerodynamic demand amplification dominates over VPD-driven ET suppression across temperate maritime "
        "Great Britain (net ET +7.28 to +10.58 mm yr⁻¹; net drought runoff −3.40 to −6.50 mm yr⁻¹), while revealing substantial "
        "structural attribution uncertainty (41.5% vs. 10.7% buffering) that motivates flux-tower constraints."
    )
    doc.add_paragraph(
        "I confirm that this manuscript is original, has not been published previously, and is not under consideration by any "
        "other journal. There are no competing financial or non-financial interests, and all generative AI assistance is "
        "transparently disclosed in accordance with Inter-Research policy."
    )
    doc.add_paragraph(
        "Yours sincerely,\n\nZijie Deng\n"
        "Jiangxi Provincial Key Laboratory of Water Resources Allocation and Efficient Utilization\n"
        "Jiangxi University of Water Resources and Electric Power, Nanchang 330099, China\n"
        "E-mail: 3335196397vip@gmail.com"
    )
    out_path = PKG_DIR / "Cover_Letter_Climate_Research.docx"
    doc.save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    build_manuscript_docx()
    build_supplementary_docx()
    build_cover_letter_docx()
    print("V3.0 SUBMISSION PACKAGE BUILT SUCCESSFULLY.")
