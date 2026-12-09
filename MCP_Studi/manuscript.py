"""Build the two editable manuscripts from the verified experiment tables."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import re

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

OUT = Path(__file__).resolve().parent
TEMPLATE = Path.home() / "Downloads/JSCI_Word_Template.docx"

REFERENCES = [
    "X. Zhu, Y. Ren, Y. Cao, X. Lin, F. Fang, and Y. Li, “Reliably bounding false positives: "
    "A zero-shot machine-generated text detection framework via multiscaled conformal prediction,” "
    "in Proc. 63rd Annu. Meeting Assoc. Comput. Linguistics, vol. 1, Vienna, Austria, 2025, "
    "pp. 12298–12319, doi: 10.18653/v1/2025.acl-long.601.",
    "Y. Li, Q. Li, L. Cui, W. Bi, Z. Wang, L. Wang, et al., “MAGE: Machine-generated text detection "
    "in the wild,” in Proc. 62nd Annu. Meeting Assoc. Comput. Linguistics, vol. 1, Bangkok, Thailand, "
    "2024, pp. 36–53, doi: 10.18653/v1/2024.acl-long.3.",
    "E. Mitchell, Y. Lee, A. Khazatsky, C. D. Manning, and C. Finn, “DetectGPT: Zero-shot machine-generated "
    "text detection using probability curvature,” in Proc. 40th Int. Conf. Machine Learning, 2023, "
    "pp. 24950–24962. [Online]. Available: https://proceedings.mlr.press/v202/mitchell23a.html",
    "J. Su, T. Zhuo, D. Wang, and P. Nakov, “DetectLLM: Leveraging log rank information for zero-shot detection "
    "of machine-generated text,” in Findings Assoc. Comput. Linguistics: EMNLP, Singapore, 2023, "
    "pp. 12395–12412, doi: 10.18653/v1/2023.findings-emnlp.827.",
    "A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever, “Language models are unsupervised "
    "multitask learners,” OpenAI, 2019. [Online]. Available: "
    "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf",
]
METHODS = [
    ("full", "fixed75", "F75"), ("full", "fixed100", "F100"), ("full", "fixed150", "F150"),
    ("full", "quantile6", "Q6"), ("adaptive", "fixed100", "P+F100"), ("adaptive", "quantile6", "P+Q6"),
]
MAPPING = [
    ("Data manusia dan data uji", "Human calibration and testing",
     "§3.1, hlm. 12300 dan §5.1, hlm. 12302. Paper memakai 5.000 teks manusia untuk kalibrasi dan 2.500 teks per label untuk uji.",
     "Sec. 3.1, p. 12300 and Sec. 5.1, p. 12302. Calibration uses 5,000 human texts, with 2,500 test texts per class.",
     "siapkan-mage.py, mcpstudy/data.py, study.py", 
     "Manusia train MAGE untuk desain dan kalibrasi. Manusia dan AI test MAGE untuk evaluasi. Desain menggunakan 500 teks dan kalibrasi 2.000.",
     "MAGE train humans supply design and calibration. MAGE test supplies evaluation. Design has 500 texts and calibration has 2,000."),
    ("Orientasi skor", "Score orientation",
     "§3.2, pers. (5) dan §5.1, hlm. 12300, 12303. Sigmoid berarah dan GPT‑2 XL untuk detektor statistik yang dibahas.",
     "Sec. 3.2, (5) and Sec. 5.1, pp. 12300, 12303. The paper orients scores through a sigmoid and uses GPT-2 XL for the statistical predictors discussed here.",
     "mcpstudy/scoring.py::score_lm, study.py::score",
     "Rerata log-probabilitas dan negatif rerata log-rank berorientasi ke AI. Urutan skor dipakai langsung.",
     "Mean log probability and negative mean log-rank already increase toward machine text. Their ordering is used directly."),
    ("Kelompok panjang", "Length grouping",
     "§3.3, pers. (6)–(7), hlm. 12300–12301, dan Lamp. F, hlm. 12313. Lebar tetap utama 100 token.",
     "Sec. 3.3, (6)–(7), pp. 12300–12301, and App. F, p. 12313. Main width is 100 tokens.",
     "mcpstudy/calibration.py::fixed_bins, balanced_bins",
     "Panjang dibatasi 512 token. Kode meliputi sisa interval dengan batas akhir 513. Q6 mempelajari batas dari panjang pada desain.",
     "Lengths are capped at 512. The terminal edge is 513, including the last partial interval. Q6 learns edges from design lengths."),
    ("Ambang dan keputusan", "Threshold and decision",
     "§2, pers. (1), §3.3–3.4, Algoritme 1 dan Lamp. B, hlm. 12299, 12301, 12310–12311.",
     "Sec. 2, (1), Secs. 3.3–3.4, Algorithm 1, and App. B, pp. 12299, 12301, 12310–12311.",
     "mcpstudy/calibration.py::conformal_threshold, predict",
     "Urutan atas per kelompok dan keputusan ketat skor > ambang. Ambang +∞ jika orde tidak tersedia merupakan keputusan implementasi lokal.",
     "Within-bin upper order statistic and strict score > threshold rule. The local implementation uses +∞ for an unavailable order statistic."),
    ("Target dan tolok ukur", "Targets and comparisons",
     "§5.1–5.3 dan Tabel 2, hlm. 12302–12303, serta Lamp. H, Tabel 10, hlm. 12316.",
     "Secs. 5.1–5.3 and Table 2, pp. 12302–12303, plus App. H, Table 10, p. 12316.",
     "mcpstudy/pipeline.py::_metrics, study.py::evaluate",
     "α 1% dan 0,5% dari enam nilai paper. FPR diukur pada data uji. F100 dengan scoring penuh adalah baseline lokal.",
     "The study selects 1% and 0.5% from six nominal levels. FPR is measured on test data. F100 with full scoring is the local baseline."),
]


def read(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt(x, scale=1, lang="en", signed=False):
    s = f"{x*scale:+.2f}" if signed and abs(x) > 1e-8 else f"{x*scale:.2f}"
    return s.replace(".", ",") if lang == "id" else s


def percent(row, key, lang):
    return fmt(float(row[key]), 100, lang) + "%"


def add_field(p, label):
    node = OxmlElement("w:fldSimple")
    node.set(qn("w:instr"), label)
    p._p.append(node)


def no_numbering(p):
    n = p._p.get_or_add_pPr().get_or_add_numPr()
    n.get_or_add_numId().val = 0


def page_columns(section, n):
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        section._sectPr.append(cols)
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), "400")


def draft_document():
    d = Document()
    section = d.sections[0]
    for name in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(section, name, Inches(1))
    for name in ("Normal", "Title", "Heading 1", "Heading 2", "Caption"):
        style = d.styles[name]
        style.font.name, style.font.color.rgb = "Times New Roman", RGBColor(0, 0, 0)
        for f in style.element.xpath("./w:rPr/w:rFonts"):
            for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
                f.attrib.pop(qn(f"w:{attr}"), None)
    normal = d.styles["Normal"]
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.08
    normal.paragraph_format.space_after = Pt(5)
    title = d.styles["Title"]
    title.font.size, title.font.bold = Pt(18), True
    for line in title.element.xpath("./w:pPr/w:pBdr/w:bottom"):
        line.set(qn("w:val"), "nil")
    d.styles["Heading 1"].font.size = Pt(15)
    d.styles["Heading 2"].font.size = Pt(12)
    d.styles["Caption"].font.size = Pt(10)
    d.styles["Caption"].font.italic = False
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(footer, "PAGE")
    return d


def journal_document():
    d = Document(TEMPLATE)
    wide = deepcopy(d.sections[0]._sectPr)
    for tag in ("headerReference", "footerReference", "titlePg", "pgNumType"):
        for element in wide.findall(qn(f"w:{tag}")):
            wide.remove(element)
    for node in list(d._element.body):
        if node.tag != qn("w:sectPr"):
            d._element.body.remove(node)
    body = d._element.body
    body.replace(body.sectPr, wide)
    for key, rel in list(d.part.rels.items()):
        if rel.reltype.rsplit("/", 1)[-1] in {"header", "footer", "image", "hyperlink", "oleObject"}:
            d.part.drop_rel(key)
    for p in d.sections[0].footer.paragraphs:
        p.clear()
    foot = d.sections[0].footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    add_field(foot, "PAGE")
    setting = d.settings.element.find(qn("w:evenAndOddHeaders"))
    if setting is not None:
        d.settings.element.remove(setting)
    return d


class Manuscript:
    def __init__(self, lang, tag):
        self.en = lang == "en"
        self.lang = lang
        self.tag = tag
        self.final = tag == "holdout"
        self.rows = read(f"evaluation_{tag}")
        self.cache = read("evaluation_cache")
        self.thresholds = read("thresholds_frozen" if self.final else "thresholds_cache")
        if self.final:
            data = read("scores_holdout")
            self.changed_budget = sum(int(r["n_input_full"]) > int(r["n_input_adaptive"]) for r in data)
            full = sum(int(r["n_input_full"]) - 1 for r in data)
            partial = sum(int(r["n_input_adaptive"]) - 1 for r in data)
            self.reduction = 100 * (full-partial)/full
            quantile = [r for r in self.rows if r["grouping"] == "quantile6" and r["scoring"] == "full"]
            prefixes = read("adaptive_score_effect_holdout")
            assert all(float(r["delta_tpr_pp"]) > 0 and float(r["delta_fpr_pp"]) <= 1e-8 for r in quantile)
            assert all(float(r["delta_tpr_matched_pp"]) < 0 for r in prefixes)
        if self.en:
            self.doc = journal_document()
        else:
            self.doc = draft_document()
        self.width = (self.doc.sections[0].page_width - self.doc.sections[0].left_margin
                      - self.doc.sections[0].right_margin) / Inches(1)
        self.heading_no = 0
        self.table_no = 0
        self.figure_no = 0

    def pick(self, id_text, en_text):
        return en_text if self.en else id_text

    def paragraph(self, id_text, en_text, bold_lead=None):
        p = self.doc.add_paragraph(style="PARA" if self.en else "Normal")
        if bold_lead:
            p.add_run(bold_lead + " ").bold = True
        p.add_run(self.pick(id_text, en_text))
        return p

    def heading(self, id_text, en_text, level=1, numbered=True):
        if self.en:
            label = en_text.upper()
            if level == 1 and numbered:
                roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"]
                label = f"{roman[self.heading_no]}. {label}"
                self.heading_no += 1
            p = self.doc.add_paragraph(label, style="H1" if level == 1 else "H2_First")
            no_numbering(p)
        else:
            p = self.doc.add_heading(id_text, level=level)
        p.paragraph_format.keep_with_next = True
        return p

    def columns(self, n, start=WD_SECTION_START.CONTINUOUS):
        if not self.en:
            return
        s = self.doc.add_section(start)
        page_columns(s, n)
        br = self.doc.paragraphs[-1]
        br.paragraph_format.space_after = Pt(0)
        br.paragraph_format.line_spacing = Pt(2)
        br.add_run().font.size = Pt(2)

    def equation(self, expression, number):
        p = self.doc.add_paragraph(style="Equation" if self.en else "Normal")
        p.paragraph_format.space_after = Pt(3)
        span = 3.25 if self.en else self.width
        p.paragraph_format.tab_stops.add_tab_stop(Inches(span), WD_TAB_ALIGNMENT.RIGHT)
        math = OxmlElement("m:oMath")
        r = OxmlElement("m:r")
        text = OxmlElement("m:t")
        text.text = expression
        r.append(text)
        math.append(r)
        p._p.append(math)
        p.add_run(f"\t({number})")
        return p

    def table(self, title, heads, rows, fractions, font=9, numeric_from=None):
        self.table_no += 1
        caption = self.doc.add_paragraph(style="Table Title" if self.en else "Caption")
        caption.paragraph_format.keep_with_next = True
        roman = ("I", "II", "III", "IV", "V", "VI")
        lead = f"TABLE {roman[self.table_no-1]}" if self.en else f"Tabel {self.table_no}."
        caption.add_run(lead + ("\n" if self.en else " ")).bold = True
        caption.add_run(title)
        t = self.doc.add_table(rows=1, cols=len(heads))
        t.style = "Normal Table" if self.en else "Table Grid"
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "bottom", "insideH"):
            line = OxmlElement(f"w:{edge}")
            line.set(qn("w:val"), "single")
            line.set(qn("w:sz"), "5")
            line.set(qn("w:color"), "A8A8A8")
            borders.append(line)
        t._tbl.tblPr.append(borders)
        t.autofit = False
        for c, ratio in zip(t.columns, fractions):
            c.width = Inches(self.width * ratio)
        t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for i, vals in enumerate([heads, *rows]):
            row = t.rows[0] if i == 0 else t.add_row()
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for j, (c, val, ratio) in enumerate(zip(row.cells, vals, fractions)):
                c.width = Inches(self.width * ratio)
                p = c.paragraphs[0]
                p.paragraph_format.space_before = Pt(1.5)
                p.paragraph_format.space_after = Pt(1.5)
                p.paragraph_format.line_spacing = 1.03
                if numeric_from is not None and j >= numeric_from:
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                if i == 0:
                    p.paragraph_format.keep_with_next = True
                    shade = OxmlElement("w:shd")
                    shade.set(qn("w:fill"), "EAEAEA")
                    c._tc.get_or_add_tcPr().append(shade)
                r = p.add_run(str(val))
                r.font.name = "Times New Roman"
                r.font.size = Pt(font)
                r.bold = i == 0
        return t

    def chart(self):
        self.figure_no += 1
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        shape = p.add_run().add_picture(str(OUT / f"fpr_tpr_{self.tag}_{self.lang}.png"),
                                       width=Inches(min(self.width - .12, 6.8)))
        shape._inline.docPr.set("descr", "Four plots compare empirical FPR and TPR by score and target alpha.")
        q = self.doc.add_paragraph(style="Fig Caption" if self.en else "Caption")
        no_numbering(q)
        q.add_run(self.pick("Gambar 1. ", "FIGURE 1. ")).bold = True
        q.add_run(self.pick(
            "FPR dan TPR pada kohort analisis utama. Garis putus-putus menunjukkan target nominal. Titik pada atau di kiri garis memenuhi target pada data uji.",
            "Empirical FPR and TPR in the main analysis cohort. Dashed lines mark the nominal targets. Points at or to the left meet the target on this test set."))
        q.paragraph_format.keep_with_next = False

    def selected(self, a, predictor, method):
        scoring, grouping, _ = next(m for m in METHODS if m[2] == method)
        return next((r for r in self.rows if r["predictor"] == predictor and float(r["alpha"]) == a
                     and (r["scoring"], r["grouping"]) == (scoring, grouping)), None)

    def best_within(self):
        winners = []
        for a in (.01, .005):
            target = [r for r in self.rows if float(r["alpha"]) == a and r["meets_empirical_target"] == "True"]
            winners.append(max(target, key=lambda r: (float(r["tpr"]), -float(r["fpr"]))) if target else None)
        return winners

    def best_sentence(self, english=False):
        parts = []
        for a, r in zip((.01, .005), self.best_within()):
            lang = "en" if english else "id"
            target = fmt(a, 100, lang) + "%"
            if r is None:
                parts.append(f"No tested configuration met the {target} target." if english else
                             f"Pada target {target}, seluruh konfigurasi melampaui FPR nominal.")
                continue
            model = "Likelihood" if r["predictor"] == "likelihood" else "Log-rank"
            method = next(m for s, g, m in METHODS if (s, g) == (r["scoring"], r["grouping"]))
            names = {"F75": "75-token bins", "F100": "100-token bins", "F150": "150-token bins",
                     "Q6": "six quantile bins", "P+F100": "adaptive scoring with 100-token bins",
                     "P+Q6": "adaptive scoring with six quantile bins"}
            id_names = {"F75": "interval 75 token", "F100": "interval 100 token", "F150": "interval 150 token",
                        "Q6": "enam kelompok kuantil", "P+F100": "penskoran adaptif dan interval 100 token",
                        "P+Q6": "penskoran adaptif dan enam kelompok kuantil"}
            f, t = percent(r, "fpr", lang), percent(r, "tpr", lang)
            if english:
                parts.append(f"At the {target} target, {model.lower()} with {names[method]} yielded the "
                             f"highest observed detection rate among target-meeting configurations "
                             f"({t} detected at a {f} false positive rate).")
            else:
                parts.append(f"Pada target {target}, {model} dengan {id_names[method]} mencapai TPR tertinggi "
                             f"di antara konfigurasi yang memenuhi target, yaitu {t} dengan FPR {f}.")
        return " ".join(parts)

    def front(self):
        title = self.pick(
            "Kalibrasi Konformal Multiskala untuk Deteksi Teks AI dengan Kelompok Panjang dan Anggaran Token Adaptif",
            "Adaptive Binning and Token Budgets for Machine-Generated Text Detection")
        self.doc.core_properties.title = title
        self.doc.core_properties.author = ""
        self.doc.core_properties.subject = self.pick("Draf penelitian deteksi teks AI", "Research manuscript")
        self.doc.core_properties.comments = ""
        self.doc.core_properties.last_modified_by = ""
        p = self.doc.add_paragraph(title, style="Paper Title" if self.en else "Title")
        p.paragraph_format.keep_with_next = True
        if self.en:
            p = self.doc.add_paragraph("[Author full name(s)]", style="AU")
            p.add_run("1").font.superscript = True
            p = self.doc.add_paragraph(style="PI_No Space")
            r = p.add_run("1")
            r.font.superscript = True
            r.font.size = Pt(7)
            p.add_run("[Department, institution, city, country]").font.size = Pt(7)
            self.doc.add_paragraph("Corresponding author: [Full name and email address]", style="PI")
            self.doc.add_paragraph("Funding: [Insert funder and grant number or confirm no external funding.]",
                                   style="footnote text")
        else:
            self.paragraph("[Nama penulis] | [Afiliasi] | [Surel penulis korespondensi]", "")
        cohort_en = (
            "The locked protocol was evaluated on a separate 2,500-document partition of the same benchmark, "
            "with 1,250 human and 1,250 generated documents. The design and calibration partitions comprised 500 design documents "
            "and 2,000 human calibration documents." if self.final else
            "The analysis used 2,500 previously evaluated documents, with 1,250 human and 1,250 generated documents. "
            "A separate holdout was reserved. Adaptive scoring was exercised in a model pilot.")
        cohort_id = (
            "Protokol yang telah dibekukan diuji pada 2.500 dokumen terpisah dari benchmark yang sama. "
            "Bagian uji memuat 1.250 teks manusia dan 1.250 teks buatan model." if self.final else
            "Hasil deteksi berasal dari 2.500 teks uji yang pernah dievaluasi. Data uji terpisah sudah dipetakan. "
            "Aturan penskoran adaptif telah dijalankan pada pilot model.")
        improvements_en = (
            f"Full-score quantile bins improved detection at equal or lower false positive rates against the 100-token baseline. "
            f"Adaptive scoring used {fmt(self.reduction)}% fewer targets and reduced detection in every matched comparison. "
            if self.final else "")
        improvements_id = (
            f"Kuantil dengan skor penuh menaikkan TPR dengan FPR tetap atau lebih rendah dari baseline untuk kedua predictor. "
            f"Prefiks mengurangi target skor sebesar {fmt(self.reduction, lang='id')}% dan menurunkan TPR pada semua perbandingan sekelompok. "
            if self.final else "")
        en = ("Conformal calibration can limit false positives in machine-generated text detection, but narrow length bins "
              "can lack enough calibration examples. "
              "We examine two separable changes to this pipeline on an English-language benchmark. The first uses design-set "
              "length quantiles to define six calibration groups. The second adopts a sublinear prefix budget to compute "
              "mean next-token log probability and negative mean log rank, while preserving the length feature used for grouping. "
              f"{cohort_en} "
              "We compare 75-, 100-, and 150-token bins, quantile bins, and combinations with adaptive scoring when paired scores "
              "are available. The smallest quantile bin contained 311 calibration texts, enough for finite thresholds at both "
              f"nominal targets. {improvements_en}{self.best_sentence(True)} "
              "One benchmark split and shifting human source mixtures limit generalization.")
        id_text = ("Pengelompokan panjang pada kalibrasi konformal dapat memisahkan distribusi skor teks pendek dan panjang. "
                   "Pada target positif palsu yang ketat, kelompok kecil dapat menghasilkan ambang tak hingga. Studi ini menguji "
                   "lebar tetap 75, 100, dan 150 token, enam kelompok kuantil, serta anggaran prefiks yang tumbuh sublinear untuk "
                   "likelihood dan log-rank GPT-2 XL. Panjang pengelompokan dibatasi 512 token dan dipertahankan ketika anggaran skor berubah. "
                   f"{cohort_id} Kelompok kuantil terkecil memuat 311 teks kalibrasi sehingga semua ambang berhingga pada kedua target. "
                   f"{improvements_id}{self.best_sentence()} Perbedaan komposisi sumber teks manusia membatasi inferensi tentang kontrol FPR pada populasi lain.")
        abs_text = self.pick(id_text, en)
        if self.en:
            count = len(re.findall(r"\b[\w.-]+(?:,[0-9]+)?\b", abs_text))
            if count < 200:
                abs_text += " The comparison uses human-only calibration and reports both detection and false alarm rates for each configuration."
                count = len(re.findall(r"\b[\w.-]+(?:,[0-9]+)?\b", abs_text))
            assert 200 <= count <= 250, count
            for style, label, text in (
                ("Abstract", "ABSTRACT", abs_text),
                ("IT", "INDEX TERMS",
                 "conformal prediction, false positive rate, machine-generated text detection, token budget"),
            ):
                p = self.doc.add_paragraph(style=style)
                lead = p.add_run(label)
                prop = OxmlElement("w:rStyle")
                prop.set(qn("w:val"), "H5CharChar")
                lead._r.get_or_add_rPr().append(prop)
                p.add_run(" " + text)
            self.columns(2)
        else:
            self.heading("Abstrak", "")
            self.paragraph(abs_text, "")
            self.paragraph("deteksi teks AI, kalibrasi konformal, kuantil panjang, anggaran token", "",
                           bold_lead="Kata kunci")


    def background(self):
        self.heading("Pendahuluan", "Introduction")
        self.paragraph(
            "Pada deteksi teks buatan model, kesalahan menandai tulisan manusia sebagai AI membuat pemilihan ambang sama pentingnya dengan pemilihan detektor. Zhu dkk. [1] mengusulkan Multiscaled Conformal Prediction (MCP), yang mengalibrasi ambang secara terpisah menurut panjang. Lebar kelompok tetap mudah diterapkan, tetapi kelompok langka dapat kehabisan sampel untuk memperkirakan ekor distribusi pada target yang ketat.",
            "In machine-generated text detection, a false positive attributes human writing to a model. Threshold selection therefore matters alongside the design of the detector. Zhu et al. [1] proposed Multiscaled Conformal Prediction (MCP), which calibrates a separate threshold for each length interval. Fixed-width bins are straightforward to implement, but rare bins may lack enough calibration examples to estimate the tail at stringent error targets.")
        self.paragraph(
            "Studi ini menggunakan Machine-generated Text Detection in the Wild (MAGE) [2] untuk menilai dua perubahan. Kelompok kuantil mengubah jumlah dan sebaran teks manusia yang menentukan ambang per kelompok. Prefiks adaptif mengubah banyaknya token berurutan yang menyumbang pada skor. Menahan salah satu komponen tetap memungkinkan efek komponen lain dibandingkan pada teks, model dasar, dan α yang sama.",
            "This study uses the Machine-generated Text Detection in the Wild benchmark (MAGE) [2] to evaluate two changes. Quantile bins change which human examples determine each threshold. An adaptive prefix changes how many consecutive tokens contribute to each score. Holding either component fixed allows the effect of the other to be assessed on the same documents, scoring model, and nominal target.")
        self.heading("Studi terkait", "Related Work")
        self.paragraph(
            "Mitchell dkk. [3, §2 dan §5] membandingkan log-probabilitas teks dengan detektor berbasis kurvatur, sedangkan Su dkk. [4, §2] menjelaskan statistik log-rank dan memakainya dalam detektor yang berbeda. Studi ini menguji masing-masing statistik sebagai predictor tunggal dari GPT-2 XL [5]. MCP memanfaatkan skor dengan orientasi yang konsisten dan menangani perbedaan ambang sepanjang rentang panjang [1, §3].",
            "Mitchell et al. [3, Secs. 2 and 5] evaluated log probability alongside a curvature-based detector. Su et al. [4, Sec. 2] described the log-rank statistic and used it in detectors based on ratios and perturbations. Here, each statistic is used individually and computed with GPT-2 XL [5]. MCP takes an oriented detector score and allows decision thresholds to vary across length intervals [1, Sec. 3].")
        self.paragraph(
            "Zhu dkk. [1, Tabel 2, hlm. 12303] melaporkan TPR/F1 RealDet pada target 0,5% sebesar 52,60%/68,67% untuk likelihood dan 58,28%/73,36% untuk log-rank. Tabel 2 menampilkan Fast-DetectGPT dan Binoculars untuk MAGE, sedangkan Lampiran H, Tabel 10, menampilkan juga likelihood dan log-rank untuk MAGE, masing-masing 35,44%/52,21% dan 44,60%/61,53% pada target tersebut. Perbedaan set evaluasi, ukuran kalibrasi dan protokol membuat angka paper berguna sebagai konteks. Ambang Vanilla di Tabel 2 dipilih menggunakan set uji.",
            "Zhu et al. [1, Table 2, p. 12303] reported RealDet TPR/F1 at the 0.5% target of 52.60%/68.67% for likelihood and 58.28%/73.36% for log-rank. Their main MAGE table shows Fast-DetectGPT and Binoculars. Appendix H, Table 10, also gives MAGE results for likelihood (35.44%/52.21%) and log-rank (44.60%/61.53%) at that target. Differences in evaluation samples, calibration size, and protocol make these contextual comparisons. The vanilla thresholds in Table 2 were selected on the test set.")

    def methods(self):
        self.heading("Metode", "Methods")
        self.heading("Panjang teks dan anggaran skor", "Text Length and Scoring Budget", level=2)
        self.paragraph(
            "Tokenizer GPT-2 membaca teks dari awal tanpa token khusus. Panjang kelompok L adalah jumlah token setelah pemotongan kanan pada 512. Scoring penuh memakai m = L. Aturan prefiks memakai persamaan (1), dengan konstanta 128 dipilih sebelum evaluasi sebagai panjang acuan kompresi. Teks dengan 2–128 token mempertahankan semua token. Teks yang lebih panjang memakai m token pertama dan m bertambah hingga 256 ketika L mencapai 512. Panjang di bawah dua ditolak karena pasangan konteks–target belum terbentuk.",
            "The GPT-2 tokenizer reads the document from its beginning and inserts no special tokens. The grouping length L is the token count after right truncation at 512. Full scoring uses m = L. The prefix rule in (1) uses 128 as a reference length fixed before evaluation. Inputs of 2–128 tokens retain every token. Longer inputs use the first m tokens, with a maximum of 256 at L = 512. The implementation rejects inputs with fewer than two tokens because next-token scoring requires a context and target.")
        self.equation("m = min(L, ⌈√(128L)⌉)", 1)
        self.paragraph(
            "Panjang untuk pengelompokan selalu L. Jumlah target skor adalah m − 1 karena token pertama menyediakan konteks awal. Pada run berpasangan, kedua skor dihitung dari satu forward pass kausal per teks. Logit posisi yang masuk prefiks bergantung pada token sebelumnya, sehingga agregasi prefiks dapat memakai keluaran posisi yang sama. Penghematan waktu inferensi memerlukan forward khusus prefiks dan belum diukur.",
            "Grouping always uses L. The number of scored targets is m − 1 because the first token provides the initial context. Paired inference obtains both aggregates from one causal forward pass. The retained logits depend only on preceding tokens, so both summaries can use the same per-position outputs. Measuring end-to-end speed savings would require a separate prefix-only inference run.")
        self.heading("Likelihood dan log-rank", "Likelihood and Log-Rank", level=2)
        self.paragraph(
            "Untuk target xₜ, zₜ(v) adalah logit token v setelah konteks x₁,…,xₜ₋₁, dan pₜ adalah probabilitas softmax. Peringkat rₜ adalah satu ditambah banyaknya logit yang lebih besar dari logit target. Logit seri berbagi peringkat. Kedua skor meningkat ke arah label AI. Likelihood menyatakan rerata log-probabilitas target.",
            "For target xₜ, let zₜ(v) be the logit for vocabulary item v given x₁,…,xₜ₋₁, and let pₜ be its softmax probability. Rank rₜ is one plus the number of logits strictly greater than the target logit, so ties share rank. Both statistics increase toward the machine-generated class. Likelihood denotes the mean log probability.")
        self.equation("Sₗᵢₖ = (∑ log pₜ(xₜ))/(m − 1)", 2)
        self.equation("Sᵣₐₙₖ = −(∑ log rₜ)/(m − 1)", 3)
        self.paragraph(
            "Penjumlahan pada (2) dan (3) mencakup t = 2,…,m. Paper menggunakan fungsi sigmoid berarah untuk nonkonformitas [1, §3.2]. Dengan orientasi yang sudah disamakan, transformasi monoton ketat mempertahankan urutan dan keputusan berbasis orde statistik. Implementasi menggunakan nilai skor langsung.",
            "The sums in (2) and (3) run over t = 2,…,m. The paper maps detector outputs through an oriented sigmoid [1, Sec. 3.2]. Given the same orientation, a strictly increasing transform preserves ranking and decisions based on order statistics. The local implementation uses the oriented scores directly.")
        self.heading("Batas kelompok dan kalibrasi", "Length Bins and Calibration", level=2)
        cuts = [int(r["lower"]) for r in self.thresholds if r["predictor"] == "likelihood"
                and r["grouping"] == "quantile6" and r["scoring"] == "full" and float(r["alpha"]) == .01] + [513]
        cut_text = ", ".join(map(str, cuts))
        self.paragraph(
            "Skema tetap menggunakan lebar w dan interval bilangan bulat setengah terbuka. Tepi terakhir 513 memasukkan semua nilai L hingga 512. Skema Q6 memakai lima titik potong berbasis hitungan kumulatif desain yang mendekati kelipatan seperenam sampel. Panjang yang sama tetap satu kelompok. Jumlah enam menyamai baseline F100. Tepi Q6 yang dipakai ialah " + cut_text + ".",
            "Fixed schemes use width w and half-open integer intervals. A terminal edge of 513 includes all lengths through 512. Q6 uses five cut points closest to successive sixths of cumulative design counts, with equal lengths kept together. The six bins match F100. The Q6 edges used were " + cut_text + ".")
        self.paragraph(
            "Pada kelompok b, ambang adalah skor manusia kalibrasi di urutan menaik k dari nᵦ contoh. Jika k > nᵦ, ambang +∞ meniadakan prediksi AI pada kelompok tersebut. Keputusan positif memakai perbandingan ketat pada (5). Syarat ambang berhingga nᵦ ≥ 1/α − 1 menghasilkan minimum 99 dan 199 observasi pada masing-masing target.",
            "For bin b, the threshold qᵦ is the kth smallest human calibration score among nᵦ examples. When k > nᵦ, qᵦ is +∞ and the bin issues no positive labels. Equation (5) uses a strict comparison. The condition nᵦ ≥ 1/α − 1 for a finite threshold gives minima of 99 and 199 observations at the two nominal levels.")
        self.equation("k = ⌈(nᵦ + 1)(1 − α)⌉", 4)
        self.equation("ŷ = 1{S > qᵦ}", 5)
        self.paragraph(
            "Dengan batas dan aturan skor yang telah dibekukan, jaminan konformal membatasi peluang salah tanda untuk contoh manusia baru yang exchangeable dengan kalibrasi dalam kelompok [1, Lampiran B]. FPR empiris satu split turut bergantung pada sampel dan kesepadanan sumber.",
            "With fixed boundaries and scoring rules, the conformal result bounds the probability of flagging a new human example that is exchangeable with calibration examples within its group [1, App. B]. The empirical FPR on a single split depends on the realized samples and their source alignment.")
        self.heading("Algoritme", "Algorithm", level=2)
        p = self.paragraph("", "")
        p.paragraph_format.keep_together = True
        for i, (id_text, en_text) in enumerate([
            ("Tokenisasi teks dan simpan L.", "Tokenize each document and retain L."),
            ("Simpan skor untuk m = L dan anggaran (1).", "Aggregate scores at m = L and at budget (1)."),
            ("Bentuk batas tetap atau Q6 dari desain.", "Define fixed or design-derived Q6 edges."),
            ("Tetapkan qᵦ dari teks kalibrasi manusia.", "Compute qᵦ from human calibration scores."),
            ("Bekukan konfigurasi, lalu terapkan (5) pada teks uji.", "Freeze the configuration, then apply (5) to test texts."),
        ], 1):
            if i > 1:
                p.add_run().add_break()
            p.add_run(f"{i}. {self.pick(id_text, en_text)}")

    def design(self):
        self.heading("Rancangan eksperimen", "Experimental Design")
        self.paragraph(
            "Data lokal berasal dari 10.000 teks MAGE [2]. Seed 42 dipakai untuk sampel induk dan subset awal 5.000 teks. Studi mempertahankan 500 manusia desain dan 2.000 manusia kalibrasi dari subset tersebut. Sebanyak 2.500 teks dari bagian test induk yang tersisa (1.250 per label) dipetakan sebagai holdout. Audit memadankan teks dan label dengan snapshot lokal MAGE untuk seluruh 10.000 ID. Tidak ada duplikat teks persis di data induk setelah spasi tepi dihapus. ID prompt atau pasangan sumber tidak tersedia dalam data lokal.",
            "The local parent sample contains 10,000 MAGE documents [2]. Seed 42 was used for parent sampling and for the original 5,000-document subset. The study retains 500 human design and 2,000 human calibration texts from this subset. The remaining 2,500 documents from the parent's test partition form the holdout, with 1,250 per class. A snapshot audit matched texts and labels for all 10,000 parent records. No exact text duplicates remained after trimming outer whitespace. Prompt and source-pair identifiers were unavailable in the local data.")
        self.paragraph(
            "Keluaran arsip dan laporan terdahulu memperlihatkan bahwa 2.500 ID uji pada subset awal telah digunakan untuk membandingkan kelompok panjang. Hasilnya dipertahankan sebagai analisis eksplorasi. Audit artefak yang diperiksa tidak menemukan evaluasi terdahulu pada ID holdout. Desain dan kalibrasi memakai train sumber MAGE, sedangkan kedua kohort evaluasi memakai test sumber MAGE.",
            "Archived outputs and the earlier report show that the original 2,500 test IDs had already been used for comparisons of length groupings. Their results are treated as exploratory. The audit found no previous evaluation of the holdout IDs in the inspected artifacts. Design and calibration are drawn from the MAGE train partition, and both evaluation cohorts are drawn from the MAGE test partition.")
        self.paragraph(
            "F75, F100, dan F150 mengubah lebar kelompok dengan skor penuh yang sama. Q6 mengganti interval tetap dengan kuantil desain. P+F100 dan P+Q6 menambahkan penskoran prefiks dengan kelompok yang sama seperti pembandingnya. Matriks protokol dikunci sebelum evaluasi holdout. Metrik dihitung pada satu pembagian dan seed 42, tanpa estimasi variasi antar-seed.",
            "F75, F100, and F150 change fixed bin width with identical full scores. Q6 replaces fixed intervals with design quantiles. P+F100 and P+Q6 add adaptive-prefix scoring to the corresponding grouping. The matrix was fixed before holdout evaluation. Metrics come from one split and seed 42, with no across-seed estimate.")
        if self.final:
            settings = json.loads((OUT / "scores_holdout.json").read_text(encoding="utf-8"))
            device = settings["device"]
            runtime = "PyTorch CUDA" if device.startswith("cuda") else "PyTorch CPU"
            precision = settings["dtype"]
            self.paragraph(
                f"Scoring holdout memakai snapshot GPT-2 XL yang dikunci dan {runtime} ({precision}). Skor penuh dan skor prefiks dihitung dengan runtime dan bobot yang sama untuk desain, kalibrasi, dan holdout. Ambang dibekukan dari kalibrasi sebelum penskoran holdout. Cache skor CPU asli digunakan kembali untuk perbandingan eksplorasi kelompok panjang.",
                f"Holdout scoring used a pinned GPT-2 XL snapshot and {runtime} ({precision}). Full and prefix scores used the same runtime and weights across design, calibration, and the holdout. The thresholds were frozen before holdout scoring. The original CPU score cache was reused for exploratory grouping comparisons.")
        else:
            self.paragraph(
                "Untuk semua perbandingan kelompok panjang, cache skor GPT-2 XL pada CPU dipakai kembali karena token, skor dan split identik. Cache berisi rerata per teks tanpa keluaran per posisi. Scoring prefiks memerlukan forward pass baru. Pilot model berhasil, tetapi evaluasi deteksi dengan prefiks dan holdout masih memerlukan batch skor lengkap.",
                "The grouping comparisons reuse the archived CPU GPT-2 XL scores because the tokens, scores, and split are identical. The cache contains per-document averages only. Prefix scoring requires fresh forward passes. The model pilot completed; prefix and holdout detection metrics require complete scored batches.")
        self.paragraph(
            "AI adalah label positif. FPR = FP/(FP + TN), TPR = TP/(TP + FN), dan F1 = 2TP/(2TP + FP + FN). Perubahan FPR dan TPR dihitung dalam poin persentase terhadap F100 yang sesuai pada predictor dan α yang sama. Konfigurasi memenuhi target secara empiris apabila FPR uji ≤ α.",
            "The positive label denotes machine-generated text. FPR = FP/(FP + TN), TPR = TP/(TP + FN), and F1 = 2TP/(2TP + FP + FN). Differences in FPR and TPR are reported in percentage points relative to F100 at the same predictor and nominal level. A setting meets the empirical target when its test FPR is at most α.")
        if not self.en:
            self.table("Kesesuaian dengan Zhu dkk. [1]", ["Komponen", "Bukti di paper", "Implementasi lokal"],
                       [(r[0], r[2], f"{r[5]} ({r[4]}).") for r in MAPPING],
                       (.17, .34, .49), font=10)


    def results(self):
        self.heading("Hasil", "Results")
        self.paragraph(
            "Keenam kelompok Q6 mempunyai ambang berhingga. Jumlah teks manusia terkecil per kelompok pada F75, F100, F150, dan Q6 berturut-turut adalah 70, 87, 187, dan 311. Jumlah ambang tak hingga pada target 1% adalah 1, 1, 0, dan 0. Pada target 0,5%, jumlahnya 2, 2, 1, dan 0. Penskoran prefiks memakai kelompok yang sama, sehingga jumlah sampel per kelompok tetap.",
            "All six Q6 bins yielded finite thresholds. The smallest calibration bins in F75, F100, F150, and Q6 contained 70, 87, 187, and 311 human documents, respectively. These schemes had 1, 1, 0, and 0 infinite thresholds at the 1% target and 2, 2, 1, and 0 at 0.5%. Prefix scoring keeps the grouping feature fixed and therefore retains the same calibration counts.")
        if self.final:
            changed_id = f"{self.changed_budget:,}".replace(",", ".")
            self.paragraph(
                f"Anggaran adaptif mengubah jumlah target skor pada {changed_id} dari 2.500 dokumen holdout dan mengurangi total target yang diagregasi sebesar {fmt(self.reduction, lang='id')}%.",
                f"The adaptive budget changed the number of scoring targets in {self.changed_budget:,} of the 2,500 holdout documents and reduced the total number of aggregated targets by {fmt(self.reduction)}%.")
        for predictor, name in (("likelihood", "Likelihood"), ("logrank", "Log-rank")):
            id_clauses, en_clauses = [], []
            for a in (.01, .005):
                base, q = (self.selected(a, predictor, m) for m in ("F100", "Q6"))
                p = lambda row, key, lang: percent(row, key, lang)
                id_clauses.append(
                    f"Pada α {fmt(a, 100, 'id')}%, F100 mencatat FPR {p(base, 'fpr', 'id')} dan TPR {p(base, 'tpr', 'id')}. "
                    f"Q6 mencatat FPR {p(q, 'fpr', 'id')} dan TPR {p(q, 'tpr', 'id')} "
                    f"(ΔFPR {fmt(float(q['delta_fpr_pp']), lang='id', signed=True)} pp dan ΔTPR "
                    f"{fmt(float(q['delta_tpr_pp']), lang='id', signed=True)} pp).")
                en_clauses.append(
                    f"At α = {fmt(a, 100)}%, F100 yielded {p(base, 'fpr', 'en')} FPR and {p(base, 'tpr', 'en')} TPR. "
                    f"Q6 yielded {p(q, 'fpr', 'en')} FPR and {p(q, 'tpr', 'en')} TPR "
                    f"(ΔFPR {fmt(float(q['delta_fpr_pp']), signed=True)} pp and ΔTPR "
                    f"{fmt(float(q['delta_tpr_pp']), signed=True)} pp).")
            self.paragraph(" ".join(id_clauses), " ".join(en_clauses), bold_lead=name + ".")
        if self.final:
            for a in (.01, .005):
                id_deltas, en_deltas = [], []
                for pred in ("likelihood", "logrank"):
                    for source, new in (("F100", "P+F100"), ("Q6", "P+Q6")):
                        old, after = self.selected(a, pred, source), self.selected(a, pred, new)
                        f = (float(after["fpr"])-float(old["fpr"]))*100
                        t = (float(after["tpr"])-float(old["tpr"]))*100
                        name = "likelihood" if pred == "likelihood" else "log-rank"
                        id_deltas.append(f"{name} {source} ke {new} ({fmt(f, lang='id', signed=True)}, {fmt(t, lang='id', signed=True)})")
                        en_deltas.append(f"{name} {source} to {new} ({fmt(f, signed=True)}, {fmt(t, signed=True)})")
                self.paragraph(
                    f"Pada α {fmt(a, 100, 'id')}%, perubahan dari prefiks dengan pengelompokan yang sama (ΔFPR, ΔTPR dalam pp) ialah "
                    + ", ".join(id_deltas) + ".",
                    f"At α = {fmt(a, 100)}%, the changes from adding the prefix rule (ΔFPR, ΔTPR in pp) were "
                    + ", ".join(en_deltas) + ".")
        self.paragraph(self.best_sentence(), self.best_sentence(english=True))
        self.columns(1)
        table_title = self.pick(
            f"Hasil per konfigurasi pada {('holdout' if self.final else 'kohort eksplorasi')}. Setiap baris memuat 1.250 manusia dan 1.250 AI.",
            f"Performance by configuration on the {('holdout' if self.final else 'exploratory cohort')}. Each row uses 1,250 human and 1,250 generated documents.")
        if self.en:
            rows = []
            for pred in ("likelihood", "logrank"):
                for _, _, method in METHODS:
                    pair = [self.selected(a, pred, method) for a in (.01, .005)]
                    if pair[0] is not None:
                        rows.append([("Likelihood" if pred == "likelihood" else "Log-rank"), method,
                                     *[fmt(float(r[metric]), 100) for r in pair for metric in ("fpr", "tpr", "f1")]])
            self.table(table_title,
                       ["Predictor", "Method", "FPR 1", "TPR 1", "F1 1", "FPR 0.5", "TPR 0.5", "F1 0.5"],
                       rows, (.15, .13, .12, .12, .12, .12, .12, .12), font=9, numeric_from=2)
            self.paragraph("", "All metric entries and nominal levels in the headers are percentages. Figure 1 shows the FPR–TPR trade-off.")
        else:
            rows = []
            for pred in ("likelihood", "logrank"):
                for a in (.01, .005):
                    for _, _, method in METHODS:
                        r = self.selected(a, pred, method)
                        if r is not None:
                            measures = [fmt(float(r[m]), 100, self.lang) for m in ("fpr", "tpr", "f1")]
                            rates = [fmt(float(r[m]), lang=self.lang, signed=True) for m in ("delta_fpr_pp", "delta_tpr_pp")]
                            rows.append([("Lik." if pred == "likelihood" else "LR"), fmt(a, 100, self.lang),
                                         method, *[r[m] for m in ("tp", "fp", "tn", "fn")], *measures, *rates])
            self.table(table_title, ["Skor", "α %", "Metode", "TP", "FP", "TN", "FN", "FPR %", "TPR %", "F1 %",
                                      "ΔFPR pp", "ΔTPR pp"], rows,
                       (.063, .061, .107, .059, .058, .075, .065, .099, .099, .094, .11, .11), font=8.5, numeric_from=3)
            self.paragraph(
                "Lik. = likelihood, LR = log-rank, P = prefiks adaptif, Δ = selisih terhadap F100 pada α dan predictor yang sama. Grafik pada Gambar 1 menggunakan tabel evaluasi yang sama.",
                "")
        self.chart()
        self.columns(2)

    def discussion(self):
        self.heading("Pembahasan", "Discussion")
        self.paragraph(
            "Enam kelompok kuantil mengurangi risiko kelompok langka tanpa mengurangi jumlah kelompok dibanding F100. Ambang berhingga membuat suatu kelompok mampu menghasilkan prediksi AI. Besar TPR dan FPR tetap dipengaruhi distribusi skor dalam kelompok. Interval yang lebih rapat bisa kehilangan kemampuan mendeteksi pada panjang tertentu, sementara interval yang lebar bisa mencampur distribusi skor berbeda.",
            "The six quantile bins reduced calibration sparsity while retaining the number of groups in F100. A finite threshold allows a bin to produce positive predictions. Its TPR and FPR still depend on the within-bin score distributions. Narrow bins can lose the ability to flag texts at some lengths, whereas wider bins may combine different score distributions.")
        if self.final:
            wins = sum(r["meets_empirical_target"] == "True" and float(r["delta_tpr_pp"]) > 1e-9
                       for r in self.rows if r["scoring"] == "adaptive")
            pairs = len([r for r in self.rows if r["scoring"] == "adaptive"])
            self.paragraph(
                f"Sebanyak {wins} dari {pairs} konfigurasi–target yang memakai prefiks sekaligus memenuhi target FPR empiris dan melampaui TPR F100 untuk predictor dan α terkait. Perubahan prefiks mengurangi jumlah target yang diamati. Sinyal yang berada setelah prefiks hilang dari agregasi, sehingga efeknya dapat berbeda bagi likelihood dan log-rank.",
                f"Across the {pairs} prefix settings and nominal levels, {wins} both met the empirical FPR target and exceeded the corresponding F100 TPR for the same predictor and level. Shorter aggregation reduces the number of observed next-token targets. Signals after the prefix are omitted, so the change can affect likelihood and log-rank differently.")
            self.paragraph(
                "Sebagai pembanding historis, Q6 pada cache lama menaikkan TPR likelihood dari 9,36% menjadi 10,00% pada α 0,5% dengan FPR tetap 0,40%. Untuk log-rank pada α yang sama, TPR naik dari 14,00% menjadi 16,16% dan FPR turun dari 0,72% menjadi 0,64%, masih di atas target. Hasil historis memakai teks uji yang telah dilihat dan skor CPU dengan presisi lama.",
                "In the historical cache at α = 0.5%, Q6 changed likelihood TPR from 9.36% to 10.00% and kept FPR at 0.40%. For log-rank at the same level, TPR moved from 14.00% to 16.16%, and FPR from 0.72% to 0.64%, above the nominal target. These historical comparisons use previously inspected test documents and the archived CPU scores.")
        self.paragraph(
            "Pada holdout yang disiapkan, jarak variasi total antara komposisi kategori src teks manusia pada kalibrasi dan holdout sebesar 0,4039. Perbedaan komposisi tersebut memberi alasan empiris untuk meragukan kesepadanan, tetapi belum menetapkan penyebab suatu kesalahan tertentu. Satu positif palsu mewakili 0,08 pp, sehingga selisih kecil perlu dibaca bersama hitungan mentah.",
            "The holdout and calibration sets have a total variation distance of 0.4039 across human src categories. For example, Yelp contributes 34.25% of human calibration and 9.28% of human holdout documents. The difference raises a concrete concern about exchangeability. Individual error attribution would require a separate analysis. Each false positive represents 0.08 percentage points, so small differences are best read alongside the counts.")
        self.heading("Keterbatasan", "Limitations", level=2)
        self.paragraph(
            "Desain memakai satu pembagian, satu benchmark berbahasa Inggris, dan satu model skor. Panjang 512 adalah fitur yang tersensor, sehingga variasi panjang di atas batas itu tidak dibedakan. Kesamaan prompt dan teks hampir duplikat belum dapat diaudit dari ID yang tersedia. Penilaian ini mengukur hasil deteksi pada sampel referensi. Risiko kesalahan pada populasi baru memerlukan data kalibrasi dan evaluasi yang sesuai dengan populasi tersebut.",
            "The design uses one split, one English-language benchmark, and one scoring model. The 512-token feature censors length beyond the cap. Available identifiers cannot establish independence for related prompts or near-duplicate texts. Detection results characterize the reference samples. Error rates for a new population require calibration and evaluation matched to that population.")
        self.heading("Kesimpulan", "Conclusion")
        self.paragraph(
            "Pengelompokan kuantil menghilangkan ambang tak hingga pada kalibrasi yang diuji. " + self.best_sentence() +
            (" Skor penuh dengan kelompok kuantil menaikkan TPR pada keempat perbandingan terhadap F100, dengan FPR tetap atau lebih rendah. Prefiks menurunkan TPR pada setiap perbandingan sekelompok."
             if self.final else " Bukti untuk efek deteksi dengan prefiks menunggu evaluasi pada holdout."),
            "Quantile binning eliminated infinite thresholds on the study calibration set. " + self.best_sentence(True) +
            (" Full-score quantile bins improved TPR in all four comparisons with F100 at equal or lower FPR. The prefix rule reduced TPR in every comparison with grouping held fixed."
             if self.final else " The effect of adaptive scoring on detection remains to be evaluated on the separate holdout."))

    def end(self):
        self.heading("Ketersediaan data dan kode", "Data and Code Availability", numbered=False)
        self.paragraph(
            f"Korpus sumber tersedia melalui https://huggingface.co/datasets/yaful/MAGE. Hasil lokal ditelusuri melalui evaluation_{self.tag}.csv, thresholds_frozen.csv untuk holdout atau thresholds_cache.csv untuk eksplorasi, dan sample_results_{self.tag}.csv. Protokol, ID pembagian dan kode studi ada di folder MCP_Studi.",
            f"The source corpus is available at https://huggingface.co/datasets/yaful/MAGE. The supplied study package contains the protocol, split IDs, threshold files, per-document decisions, summary metrics, and experiment scripts. The headline results are drawn from evaluation_{self.tag}.csv. [Insert permanent repository or archive link when available.]")
        if self.en:
            self.heading("", "Declarations", numbered=False)
            self.paragraph("", "Author contributions: [Insert the author contribution statement.]")
            self.paragraph("", "Competing interests: [Declare competing interests or confirm none.]")
            self.paragraph("", "Ethics: The study used an existing public benchmark and did not recruit participants. [Confirm any applicable institutional determination.]")
            self.paragraph("", "Acknowledgment: [Add acknowledgments if applicable.]")
        self.heading("Referensi", "References", numbered=False)
        for i, ref in enumerate(REFERENCES, 1):
            p = self.doc.add_paragraph(f"[{i}] {ref}", style="References" if self.en else "Normal")
            p.paragraph_format.keep_together = True
            if self.en:
                no_numbering(p)
            else:
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.line_spacing = 1.03
                p.runs[0].font.size = Pt(11)
        if self.en:
            self.columns(1, WD_SECTION_START.NEW_PAGE)
            self.heading("", "Appendix: Alignment With the Reference Method", numbered=False)
            self.table("Alignment with Zhu et al. [1]", ["Component", "Paper Evidence", "Local Implementation"],
                       [(r[1], r[3], f"{r[6]} ({r[4]}).") for r in MAPPING],
                       (.16, .34, .50), font=9)

    def build(self, filename):
        self.front()
        self.background()
        self.methods()
        self.design()
        self.results()
        self.discussion()
        self.end()
        self.doc.save(OUT / filename)


if __name__ == "__main__":
    tag = "holdout" if (OUT / "evaluation_holdout.csv").exists() else "cache"
    Manuscript("id", tag).build("Draft_Manuskrip_MCP.docx")
    Manuscript("en", tag).build("Manuskrip_MCP_Template_Jurnal.docx")

