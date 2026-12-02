"""
Inter-Research (Climate Research) Strictly Compliant Submission Package Builder (v3.2_SUBMIT)
Official Guidelines for Authors alignment:
  - Font: Times New Roman, 12 pt throughout main text
  - Line spacing: Double-spaced (2.0) throughout main text
  - Line numbering: Restarted on EACH page (w:restart="newPage"; NOT continuous)
  - Page numbering: Centered footer page numbers on every page
  - Section structure: Title page (with Running page head, ABSTRACT, KEY WORDS) -> Page break ->
    Numbered IMRAD sections (1. INTRODUCTION, 2. MATERIALS AND METHODS, 3. RESULTS, 4. DISCUSSION,
    5. CONCLUSIONS) -> ACKNOWLEDGEMENTS -> LITERATURE CITED (hanging indent) -> Page break ->
    TABLES (three-line academic style, legends above) -> Page break -> FIGURES (300 DPI + legends)
  - Clean typographic math/Unicode rendering (zero raw LaTeX backslashes or markdown backticks)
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


def clean_latex_to_unicode(text: str) -> str:
    """Convert inline/display LaTeX notation into clean publication-grade Unicode typography."""
    s = text.replace("`", "").replace(r"\*", "*")
    # 1. Exact compound units & phrases BEFORE stripping spacing tokens
    compound = [
        (r"\mathrm{mm\,yr^{-1}}", "mm yr⁻¹"),
        (r"\mathrm{mm\,d^{-1}}", "mm d⁻¹"),
        (r"\mathrm{mm\,d^{-1}\,kPa^{-1}}", "mm d⁻¹ kPa⁻¹"),
        (r"\mathrm{m\,s^{-1}}", "m s⁻¹"),
        (r"\mathrm{g\,kg^{-1}}", "g kg⁻¹"),
        (r"^\circ\mathrm{C}", "°C"),
        (r"\overline{\mathrm{PET}}/\overline{P}", "PET̄ / P̄"),
        (r"\overline{\mathrm{VPD}}_y", "VPD̄_y"),
        (r"\overline{P}_y", "P̄_y"),
        (r"\overline{P - Q_{\mathrm{obs}}}", "mean(P − Q_obs)"),
        (r"\sum_{k=1}^{H}", "Σ_{k=1..H}"),
        (r"^{5.25588}", "^5.25588"),
        (r"^{b_{\mathrm{perc}}}", "^b_perc"),
        (r"10^{-10}", "10⁻¹⁰"),
        (r"10^{-9}", "10⁻⁹"),
        (r"10^{-5}", "10⁻⁵"),
        (r"10^{-4}", "10⁻⁴"),
        (r"10^{-3}", "10⁻³"),
        (r"10^{-2}", "10⁻²"),
        (r"10^6", "10⁶"),
        (r"^{-1}", "⁻¹"),
    ]
    for old, new in compound:
        s = s.replace(old, new)

    # 2. Remove LaTeX spacing/sizing commands
    for tok in [r"\!", r"\,", r"\;", r"\quad", r"\qquad", r"\left", r"\right", r"\bigl", r"\bigr"]:
        s = s.replace(tok, " " if tok in (r"\quad", r"\qquad") else "")

    # 3. Unwrap \mathrm{...} and \overline{...} iteratively
    for _ in range(4):
        s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"\\overline\{([^{}]*)\}", r"\1̄", s)

    # 4. Greek & math operators
    symbols = [
        (r"\partial^2", "∂²"), (r"\partial", "∂"), (r"\Delta", "Δ"),
        (r"\sigma", "σ"), (r"\alpha", "α"), (r"\beta", "β"),
        (r"\gamma", "γ"), (r"\lambda", "λ"), (r"\theta", "θ"),
        (r"\varepsilon", "ε"), (r"\mu", "μ"), (r"\times", "×"),
        (r"\le", "≤"), (r"\ge", "≥"), (r"\in", "∈"), (r"\%", "%"),
        (r"\exp", "exp"), (r"\tanh", "tanh"), (r"\max", "max"),
        (r"\min", "min"), (r"\frac{", "("), (r"\tag{", "   ("),
    ]
    for old, new in symbols:
        s = s.replace(old, new)

    s = s.replace("}{", ") / (").replace("$$", "").replace("$", "")
    s = re.sub(r"\{([A-Za-z0-9_,\.\-\+]+)\}", r"\1", s)
    s = s.replace("{", "(").replace("}", ")")
    s = re.sub(r"  +", " ", s).strip()
    return s


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(10.5)
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)


def add_running_head_header(section, text: str):
    section.different_first_page_header_footer = True
    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    run.italic = True
    run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)


def set_inter_research_style(doc: Document, double_space: bool = True, restart_line_nums: bool = True):
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style.paragraph_format.line_spacing = 2.0 if double_space else 1.15
    style.paragraph_format.space_after = Pt(0 if double_space else 6)
    style.paragraph_format.space_before = Pt(0)
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
        add_page_number_footer(sec)
        if restart_line_nums:
            lnNumType = OxmlElement("w:lnNumType")
            lnNumType.set(qn("w:countBy"), "1")
            lnNumType.set(qn("w:restart"), "newPage")
            sec._sectPr.append(lnNumType)


def set_three_line_table_borders(table):
    """Apply clean Inter-Research three-line academic table borders (top, header-bottom, bottom)."""
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "10")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    for edge in ("left", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "none")
        borders.append(el)
    tblPr.append(borders)
    # Header row bottom border
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = OxmlElement("w:tcBorders")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:color"), "000000")
        tcBorders.append(bottom)
        tcPr.append(tcBorders)


def add_rich_paragraph(doc: Document, text: str, font_size=12, bold_prefix=None, hanging=False, space_after=None, align=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    if hanging:
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(4)
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)

    cleaned = clean_latex_to_unicode(text)
    # Parse **bold** and *italic* segments cleanly
    parts = re.split(r"(\*\*.*?\*\*|\*[^\*]+?\*)", cleaned)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2])
            r.bold = True
        elif part.startswith("*") and part.endswith("*"):
            r = p.add_run(part[1:-1])
            r.italic = True
        else:
            r = p.add_run(part)
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
    return p


def add_table_from_rows(doc: Document, headers, rows, font_size=8.5):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    set_three_line_table_borders(table)
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(clean_latex_to_unicode(h))
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
    for i, row in enumerate(rows, 1):
        for j, val in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            raw = val.strip()
            is_bold = raw.startswith("**") and raw.endswith("**")
            r = p.add_run(clean_latex_to_unicode(raw.replace("**", "")))
            r.bold = is_bold
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
    doc.add_paragraph()


def build_manuscript_docx():
    text = (ROOT / "manuscript" / "DMEHO_Climate_Research_Manuscript.md").read_text(encoding="utf-8")
    doc = Document()
    set_inter_research_style(doc, double_space=True, restart_line_nums=True)
    add_running_head_header(doc.sections[0], "Deng: Monotone differentiable drought ET modeling")

    lines = text.splitlines()
    in_lit_cited = False
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_after = Pt(10)
            r = p.add_run(line[2:].strip())
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(14)
        elif line.startswith("## "):
            heading_txt = line[3:].strip()
            in_lit_cited = (heading_txt.upper() == "LITERATURE CITED")
            if heading_txt.upper() in ("1. INTRODUCTION", "TABLES", "FIGURE LEGENDS"):
                doc.add_page_break()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(heading_txt)
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(12)
        elif line.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(clean_latex_to_unicode(line[4:].strip()))
            r.bold = True
            r.italic = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(12)
        elif line.startswith("| "):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            headers = [c.strip().replace("**", "") for c in tbl_lines[0].strip("|").split("|")]
            rows = [[c.strip() for c in tl.strip("|").split("|")] for tl in tbl_lines[2:]]
            add_table_from_rows(doc, headers, rows, font_size=8.2)
            continue
        elif line.startswith("$$"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.5
            r = p.add_run(clean_latex_to_unicode(line))
            r.italic = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
        elif in_lit_cited and line.startswith("- "):
            add_rich_paragraph(doc, line[2:].strip(), font_size=11, hanging=True)
        elif line.startswith("- "):
            add_rich_paragraph(doc, "• " + line[2:].strip(), font_size=12, space_after=4)
        else:
            add_rich_paragraph(doc, line, font_size=12, space_after=6)
        i += 1

    # Figures section (300 DPI embedded, one per page for clean Inter-Research review)
    for idx, (fn, cap) in enumerate([
        ("Fig1_Framework_Flowchart.png", "Figure 1. Methodological architecture, OOD drought holdout protocol (n = 101), equal 3-seed baselines, and offline Penman–Monteith VPD sensitivity workflow."),
        ("Fig2_OOD_KGE_Aridity_Regimes.png", "Figure 2. (a) OOD daily streamflow KGE across all 101 catchments; (b) OOD catchment water-balance ET MAE vs. (P − Q_obs) across all four physical models."),
        ("Fig3_Monotonicity_Ablation_Surfaces.png", "Figure 3. Structural monotonicity ablation: UnconstrainedDiff (71.7% OOD violation at 10⁻⁹; 61.7% at 10⁻³) and Unc_L2 (63.4% at 10⁻³) vs. DMEHO (0.0% violation)."),
        ("Fig4_Mechanism_Dominance_Curvature.png", "Figure 4. Analytical VPD Dominance Index D_VPD and second-order compound interaction curvature across 101 catchments."),
        ("Fig5_Counterfactual_VPD_Attribution.png", "Figure 5. Offline Penman–Monteith VPD sensitivity decomposition (DMEHO vs. Jarvis) and net OOD drought runoff impact across 101 catchments."),
    ], 1):
        doc.add_page_break()
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(12)
        p_img.add_run().add_picture(str(FIG_DIR / fn), width=Inches(6.3))
        p_cap = doc.add_paragraph()
        p_cap.paragraph_format.line_spacing = 1.5
        p_cap.paragraph_format.space_before = Pt(8)
        r = p_cap.add_run(cap)
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.5)
        r.italic = True

    out_path = PKG_DIR / "DMEHO_Climate_Research_Manuscript.docx"
    doc.save(out_path)
    print(f"Saved {out_path}")


def build_supplementary_docx():
    doc = Document()
    set_inter_research_style(doc, double_space=False, restart_line_nums=False)
    p = doc.add_paragraph()
    r = p.add_run("Supplementary Material — Table S1: Complete 101-Catchment v3.2 Results (HY1986–HY2015, Equal 3-Seed Multi-Start)")
    r.bold = True; r.font.name = "Times New Roman"; r.font.size = Pt(12)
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
    set_inter_research_style(doc, double_space=False, restart_line_nums=False)
    for para in [
        "1 December 2026",
        "Prof. Mikhail Semenov & Prof. Nils Chr. Stenseth\nCo-Editors-in-Chief, Climate Research\nInter-Research Science Center",
        "Dear Editors-in-Chief,",
        "Please consider my original Research Article entitled \"Structural Eco-Hydraulic Monotonicity Prevents Physical "
        "Inversion in Differentiable Drought Evapotranspiration and Runoff Modeling Across Great Britain\" for publication "
        "in Climate Research.",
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
        "structural attribution uncertainty (41.5% vs. 10.7% buffering) that motivates flux-tower constraints.",
        "I confirm that this manuscript is original, has not been published previously, and is not under consideration by any "
        "other journal. There are no competing financial or non-financial interests, and all generative AI assistance is "
        "transparently disclosed in accordance with Inter-Research policy.",
        "Yours sincerely,\n\nZijie Deng\n"
        "Jiangxi Provincial Key Laboratory of Water Resources Allocation and Efficient Utilization\n"
        "Jiangxi University of Water Resources and Electric Power, Nanchang 330099, China\n"
        "E-mail: 3335196397vip@gmail.com",
    ]:
        add_rich_paragraph(doc, para, font_size=11.5, space_after=8)
    out_path = PKG_DIR / "Cover_Letter_Climate_Research.docx"
    doc.save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    build_manuscript_docx()
    build_supplementary_docx()
    build_cover_letter_docx()
    print("V3.2 INTER-RESEARCH COMPLIANT SUBMISSION PACKAGE BUILT SUCCESSFULLY.")
