"""
ARS-Revised Submission Package Builder (n = 101 CAMELS-GB Catchments) using python-docx.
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


def add_table_from_rows(doc: Document, headers, rows, font_size=8.5):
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
            add_table_from_rows(doc, headers, rows, font_size=8.2)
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
        ("Fig1_Framework_Flowchart.png", "Figure 1. Methodological architecture, zero-leakage OOD protocol, and coupled Penman-Monteith attribution workflow (n = 101)."),
        ("Fig2_OOD_KGE_Aridity_Regimes.png", "Figure 2. (a) OOD streamflow KGE across all 101 catchments; (b) OOD catchment water-balance ET MAE vs. (P - Q) by climatic regime."),
        ("Fig3_Monotonicity_Ablation_Surfaces.png", "Figure 3. Structural monotonicity ablation: UnconstrainedDiff (71.7% OOD violation) vs. DMEHO (0.0% violation across all 101 catchments)."),
        ("Fig4_Mechanism_Dominance_Curvature.png", "Figure 4. Analytical VPD Dominance Index D_VPD and second-order compound interaction curvature across 101 catchments."),
        ("Fig5_Counterfactual_VPD_Attribution.png", "Figure 5. Thermodynamically coupled Penman-Monteith VPD decomposition (demand amplification vs. stomatal closure) and net OOD drought runoff impact."),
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
    doc.add_heading("Supplementary Material — Table S1: Complete 101-Catchment Benchmark Results (HY1986–HY2015)", level=1)
    cols = ["gauge_id", "aridity", "regime", "kge_soil", "kge_gru", "kge_unc", "kge_dmeho",
            "et_wb_obs_yr", "et_dmeho_yr", "mono_viol_unc_pct", "det_demand_mm_yr", "det_stomatal_mm_yr", "dq_net_mm_yr"]
    headers = ["Gauge", "AI", "Regime", "Soil", "GRU", "Unc", "DMEHO", "ET_WB", "ET_DM", "UncV%", "dET_dem", "dET_stm", "dQ_net"]
    with open(ROOT / "results" / "full_101_benchmark_results.csv", "r", encoding="utf-8") as f:
        rows = [[row[c] for c in cols] for row in csv.DictReader(f)]
    add_table_from_rows(doc, headers, rows, font_size=7.0)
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
        "Please consider our original Research Article entitled \"Structurally Monotone Differentiable Eco-Hydraulic Modeling "
        "Prevents Physical Inversion and Improves Out-of-Distribution Water-Balance Closure\" for publication in Climate Research."
    )
    doc.add_paragraph(
        "Evaluating the complete cohort of 101 near-natural UK Benchmark Network catchments from CAMELS-GB (HY1986–HY2015) "
        "under zero-leakage out-of-distribution warm-dry holdouts and multi-start exact-adjoint calibration, we show that "
        "unconstrained differentiable hydrological hybrids violate eco-hydraulic monotonicity on 71.7% of unseen drought states, "
        "degrading out-of-sample water-balance evapotranspiration closure. Structurally enforcing monotonicity via DMEHO eliminates "
        "physical inversion completely (0.0% violation; < 1.02e-10 mm mass-balance error), significantly reduces OOD water-balance ET MAE "
        "in water-limited catchments to 23.67 mm/yr (-16.8% vs. soil-only physics, paired Wilcoxon p = 0.027; -20.4% vs. unconstrained "
        "differentiable hybrid, p = 0.082), and enables thermodynamically coupled Penman–Monteith counterfactuals "
        "demonstrating that stomatal-hydraulic closure offsets 41.5% (-5.16 mm/yr) of VPD-driven demand amplification (+12.43 mm/yr), "
        "leaving a net drought runoff decline of -3.40 mm/yr."
    )
    doc.add_paragraph(
        "Yours sincerely,\n\nZijie Deng (Corresponding Author)\n"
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
    print("ARS-REVISED SUBMISSION PACKAGE BUILT SUCCESSFULLY.")
