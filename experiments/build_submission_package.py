"""
Step 3: Build Complete Climate Research Submission Package (Word .docx)
using python-docx:
  1. submission_package/DMEHO_Climate_Research_Manuscript.docx (embedded 300-DPI figures + tables)
  2. submission_package/Supplementary_Material_Table_S1.docx (all 40 catchments)
  3. submission_package/Cover_Letter_Climate_Research.docx (addressed to Co-EICs)
  4. submission_package/Suggested_Referees.docx (5 international non-China experts)
"""
from pathlib import Path
import csv
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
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
    """Enable continuous line numbering (standard Inter-Research submission requirement)."""
    for sec in doc.sections:
        sectPr = sec._sectPr
        lnNumType = OxmlElement("w:lnNumType")
        lnNumType.set(qn("w:countBy"), "1")
        lnNumType.set(qn("w:restart"), "continuous")
        sectPr.append(lnNumType)


def add_table_from_rows(doc: Document, headers, rows, font_size=9.0):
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
    md_path = ROOT / "manuscript" / "DMEHO_Climate_Research_Manuscript.md"
    text = md_path.read_text(encoding="utf-8")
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
            p = doc.add_heading(line[2:].strip(), level=0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
        elif line.startswith("| "):
            # Parse Markdown table
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            headers = [c.strip().replace("**", "") for c in tbl_lines[0].strip("|").split("|")]
            rows = []
            for tl in tbl_lines[2:]:
                rows.append([c.strip().replace("**", "") for c in tl.strip("|").split("|")])
            add_table_from_rows(doc, headers, rows, font_size=8.8)
            continue
        elif line.startswith("$$"):
            p = doc.add_paragraph(line.replace("$$", "").strip())
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.italic = True
                r.font.size = Pt(10.5)
        else:
            clean = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
            clean = clean.replace("`", "")
            doc.add_paragraph(clean)
        i += 1

    # Append High-Resolution Figures section with captions
    doc.add_page_break()
    doc.add_heading("Figures", level=1)
    fig_specs = [
        ("Fig1_Framework_Flowchart.png", "Figure 1. Methodological architecture of the Differentiable Monotone Eco-Hydraulic Operator (DMEHO), zero-leakage out-of-distribution (OOD) warm-dry holdout protocol, fair benchmark baselines, and structural ablation workflow."),
        ("Fig2_OOD_KGE_Aridity_Regimes.png", "Figure 2. (a) Out-of-distribution (OOD) streamflow KGE skill gain (DMEHO minus ClassicSoilPhysics) across the aridity gradient of 40 near-natural CAMELS-GB catchments (1985–2015). (b) Model comparison in water-limited catchments (AI >= 0.70, n = 21)."),
        ("Fig3_Monotonicity_Ablation_Surfaces.png", "Figure 3. Structural ablation diagnostics: (a) collapsed/physically inverted stress surface of UnconstrainedDiff vs. (b) strictly monotone eco-hydraulic surface of DMEHO at gauge 54034 (AI = 0.70); (c) OOD monotonicity violation rates across all 40 catchments stratified by aridity regime."),
        ("Fig4_Mechanism_Dominance_Curvature.png", "Figure 4. Mechanistic diagnostics extracted analytically from DMEHO across 40 catchments: (a) standardized VPD Dominance Index D_VPD and (b) second-order soil–VPD compound interaction curvature d2f/(dS_rel dVPD)."),
        ("Fig5_Counterfactual_VPD_Attribution.png", "Figure 5. Counterfactual attribution of elevated VPD during OOD extreme warm-dry years across 40 catchments: (a) direct stomatal-hydraulic suppression of annual evapotranspiration (mm/yr) and (b) resulting drought runoff buffering (mm/yr)."),
    ]
    for fn, caption in fig_specs:
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(str(FIG_DIR / fn), width=Inches(6.2))
        p_cap = doc.add_paragraph(caption)
        for r in p_cap.runs:
            r.font.size = Pt(9.5)
            r.italic = True

    out_path = PKG_DIR / "DMEHO_Climate_Research_Manuscript.docx"
    doc.save(out_path)
    print(f"Saved {out_path}")


def build_supplementary_docx():
    doc = Document()
    set_default_style(doc, double_space=False)
    doc.add_heading("Supplementary Material — Table S1: Per-Catchment Benchmark Results (n = 40)", level=1)
    doc.add_paragraph(
        "Complete per-catchment out-of-distribution (OOD) warm-dry performance (1985–2015, top 5 warmest/driest years held out), "
        "physical monotonicity violation rates, VPD dominance index, and counterfactual VPD attribution across all 40 near-natural "
        "UK Benchmark Network catchments from CAMELS-GB."
    )
    cols = ["gauge_id", "aridity", "regime", "kge_soil", "kge_jarvis", "kge_ml", "kge_unconstrained", "kge_dmeho",
            "mono_viol_unc_pct", "vpd_dominance", "delta_et_vpd_mm_yr", "delta_q_vpd_mm_yr"]
    headers = ["Gauge", "AI", "Regime", "Soil KGE", "Jarvis KGE", "ML KGE", "Unc KGE", "DMEHO KGE",
               "Unc Viol%", "D_VPD", "dET_VPD", "dQ_VPD"]
    with open(ROOT / "results" / "full_40_benchmark_results.csv", "r", encoding="utf-8") as f:
        rows = [[row[c] for c in cols] for row in csv.DictReader(f)]
    add_table_from_rows(doc, headers, rows, font_size=7.8)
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
        "Prevents Physical Inversion and Improves Out-of-Distribution Drought Runoff Prediction\" for publication in Climate Research."
    )
    doc.add_paragraph(
        "Understanding how rising atmospheric vapor pressure deficit (VPD) interacts with root-zone soil moisture to regulate "
        "catchment evapotranspiration and drought runoff sits squarely within Climate Research's core focus on interactions between "
        "climate variability, terrestrial ecosystems, and water resources. While differentiable neural-physics models have recently "
        "attracted strong interest, our study uncovers a critical, previously under-documented failure mode: across 40 near-natural "
        "UK Benchmark Network catchments (CAMELS-GB, 1985–2015) tested on unseen extreme warm-dry years, an unconstrained differentiable "
        "hybrid violates basic eco-hydraulic monotonicity on 54.6% of drought states (92.3% in humid catchments), learning physically "
        "inverted responses that invalidate counterfactual climate attribution."
    )
    doc.add_paragraph(
        "To resolve this, we introduce the Differentiable Monotone Eco-Hydraulic Operator (DMEHO), which embeds sign-constrained "
        "monotonicity directly inside a strictly mass-conserving three-store hydrological model trained via exact discrete-adjoint "
        "backpropagation. DMEHO guarantees 0.0% physical violation and < 1.8e-11 mm mass-balance error everywhere, significantly "
        "outperforms classical soil-only physics (p = 0.045), fixed Jarvis soil–VPD physics (p = 0.020), and nonlinear machine learning "
        "(p = 0.00095)—with its largest gains in water-limited catchments (AI >= 0.70, median OOD KGE 0.7307 vs. 0.6676; high-VPD "
        "drought-day MAE reduced by 19.3%). Counterfactual experiments further quantify direct VPD stomatal suppression (-4.0 mm/yr mean, "
        "up to -34.5 mm/yr) and resulting drought runoff buffering (+3.3 mm/yr)."
    )
    doc.add_paragraph(
        "We confirm that this manuscript is original, has not been published previously, is not under consideration elsewhere, and "
        "complies fully with Inter-Research's Data Availability and Generative AI Disclosure policies. All code and reproducibility "
        "scripts are ready for permanent Zenodo DOI archival."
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


def build_referees_docx():
    doc = Document()
    set_default_style(doc, double_space=False)
    doc.add_heading("Suggested International Referees (Non-Host-Country Experts)", level=1)
    headers = ["Name", "Affiliation & Country", "Domain Expertise", "Rationale"]
    rows = [
        ["Dr. Gemma Coxon", "University of Bristol, UK", "Large-sample UK hydrology & CAMELS-GB", "Lead developer of CAMELS-GB and expert on UK drought hydrological modeling."],
        ["Prof. Chaopeng Shen", "Pennsylvania State University, USA", "Differentiable hydrology & physics-informed ML", "Pioneer of differentiable process-based hydrological modeling."],
        ["Prof. Kimberly A. Novick", "Indiana University Bloomington, USA", "Eco-hydraulics, VPD & soil-moisture coupling", "Leading authority on atmospheric VPD vs. soil-moisture control of evapotranspiration."],
        ["Dr. Frederik Kratzert", "Google Research / JKU Linz, Austria", "Large-sample hydrology & Caravan benchmarks", "Expert on OOD hydrological benchmarking and hybrid modeling."],
        ["Prof. Jan Seibert", "University of Zurich, Switzerland", "Conceptual catchment modeling & physical consistency", "Authority on hydrological model structure, equifinality, and benchmarking."],
    ]
    add_table_from_rows(doc, headers, rows, font_size=9.5)
    out_path = PKG_DIR / "Suggested_Referees.docx"
    doc.save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    build_manuscript_docx()
    build_supplementary_docx()
    build_cover_letter_docx()
    build_referees_docx()
    print("ALL 4 SUBMISSION PACKAGE DOCX FILES BUILT SUCCESSFULLY.")
