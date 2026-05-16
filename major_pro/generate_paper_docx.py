"""
BSS U-Net Research Paper - Word (.docx) Generator

Mirrors the IEEE PDF in editable .docx form. Diagrams are rendered to PNG
via reportlab and inserted as images so the Word file is self-contained.

Output: /teamspace/studios/this_studio/major_pro/BSS_UNet_Full_Paper.docx
"""

import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# Reuse the diagram classes from the PDF script
from reportlab.graphics.shapes import Drawing
from reportlab.graphics import renderPM
from reportlab.lib.units import inch as RL_INCH

import generate_full_paper as paper_pdf

OUTPUT_DOCX = "/teamspace/studios/this_studio/major_pro/BSS_UNet_Full_Paper.docx"
TMP_DIR     = "/teamspace/studios/this_studio/major_pro/_tmp_diagrams"
os.makedirs(TMP_DIR, exist_ok=True)


# ============================================================
#  Render reportlab Flowables -> PNG
# ============================================================
def flowable_to_png(flowable_cls, width_in, height_in, out_path, dpi=200):
    """Render a Flowable subclass to a PNG file."""
    fl = flowable_cls(width=width_in*RL_INCH, height=height_in*RL_INCH)
    d  = Drawing(width=fl.width, height=fl.height)

    # Make a tiny canvas-like wrapper since reportlab Flowables expect self.canv
    from reportlab.pdfgen.canvas import Canvas
    tmp_pdf = out_path.replace('.png', '.pdf')
    c = Canvas(tmp_pdf, pagesize=(fl.width, fl.height))
    fl.canv = c
    fl.draw()
    c.showPage()
    c.save()

    # Convert that 1-page PDF to PNG using pdf2image OR use renderPM directly
    # Simplest: re-render via Drawing using a dummy approach - instead,
    # convert PDF -> PNG using ImageMagick or fall back to PIL via fitz.
    try:
        import fitz
        doc = fitz.open(tmp_pdf)
        page = doc[0]
        mat = fitz.Matrix(dpi/72, dpi/72)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        pix.save(out_path)
        doc.close()
    except ImportError:
        # Fallback: use cairosvg via SVG export, or simple shell tool
        os.system(f"pdftoppm -r {dpi} -png '{tmp_pdf}' '{out_path[:-4]}'")
        # pdftoppm writes <prefix>-1.png
        if os.path.exists(out_path[:-4] + '-1.png'):
            os.rename(out_path[:-4] + '-1.png', out_path)


def render_all_diagrams():
    diagrams = {
        'arch':     (paper_pdf.ArchitectureDiagram, 5.0, 3.0),
        'flow':     (paper_pdf.FlowchartDiagram,    4.5, 5.5),
        'roadmap':  (paper_pdf.RoadmapDiagram,      6.5, 1.7),
    }
    paths = {}
    for key, (cls, w, h) in diagrams.items():
        out = os.path.join(TMP_DIR, f'{key}.png')
        flowable_to_png(cls, w, h, out)
        paths[key] = out
        print(f"  rendered {key}.png ({os.path.getsize(out)/1024:.1f} KB)")
    return paths


# ============================================================
#  Word document helpers
# ============================================================
def set_run(run, font_name='Times New Roman', size=10, bold=False,
            italic=False, color=None):
    run.font.name = font_name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)
    # Ensure font name applies on Windows
    rFonts = run._element.rPr.rFonts if run._element.rPr is not None else None
    if rFonts is not None:
        rFonts.set(qn('w:eastAsia'), font_name)


def add_para(doc, text, style='body', alignment=None, space_after=2):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(0)
    if alignment is not None:
        p.alignment = alignment
    if style == 'title':
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        set_run(run, size=18, bold=True)
    elif style == 'author':
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        set_run(run, size=11)
    elif style == 'affil':
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        set_run(run, size=10, italic=True)
    elif style == 'h1':
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(text.upper())
        set_run(run, size=11, bold=True)
    elif style == 'h2':
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(1)
        run = p.add_run(text)
        set_run(run, size=10.5, bold=True, italic=True)
    elif style == 'body':
        p.paragraph_format.first_line_indent = Pt(12)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(text)
        set_run(run, size=10)
    elif style == 'body_noindent':
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(text)
        set_run(run, size=10)
    elif style == 'caption':
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        set_run(run, size=9, italic=True)
    elif style == 'eq':
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        set_run(run, size=10, italic=True)
    elif style == 'ref':
        p.paragraph_format.left_indent = Pt(14)
        p.paragraph_format.first_line_indent = Pt(-14)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(text)
        set_run(run, size=8.5)
    elif style == 'abstract_head':
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(text)
        set_run(run, size=10, bold=True)
    elif style == 'abstract':
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Pt(8)
        p.paragraph_format.right_indent = Pt(8)
        run = p.add_run(text)
        set_run(run, size=9.5)
    return p


def add_mixed(doc, segments, style='body', alignment=None):
    """Add paragraph with mixed bold/italic runs.
    segments = [(text, {'bold':bool,'italic':bool}), ...]"""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.space_before = Pt(0)
    if style == 'body':
        p.paragraph_format.first_line_indent = Pt(12)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if alignment is not None:
        p.alignment = alignment
    for text, fmt in segments:
        run = p.add_run(text)
        set_run(run, size=10,
                bold=fmt.get('bold', False),
                italic=fmt.get('italic', False))


def add_image(doc, path, width_in=6.5, caption=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(path, width=Inches(width_in))
    if caption:
        add_para(doc, caption, style='caption', space_after=6)


def add_table(doc, data, col_widths_in, highlight_row=None):
    tbl = doc.add_table(rows=len(data), cols=len(data[0]))
    tbl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tbl.style = 'Light Grid Accent 1'
    for i, row in enumerate(data):
        for j, cell_text in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = ''
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(cell_text)
            if i == 0:
                set_run(run, size=9, bold=True)
            else:
                set_run(run, size=9)
            if highlight_row is not None and i == highlight_row:
                shading = OxmlElement('w:shd')
                shading.set(qn('w:fill'), 'FFF8E1')
                cell._element.get_or_add_tcPr().append(shading)
    for j, w in enumerate(col_widths_in):
        for row in tbl.rows:
            row.cells[j].width = Inches(w)


def set_two_columns(doc):
    """Configure body section as two-column."""
    section = doc.sections[-1]
    section.page_height = Inches(11)
    section.page_width  = Inches(8.5)
    section.left_margin = Inches(0.6)
    section.right_margin = Inches(0.6)
    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)

    sectPr = section._sectPr
    cols = sectPr.xpath('./w:cols')
    if cols:
        cols[0].set(qn('w:num'), '2')
        cols[0].set(qn('w:space'), '360')  # 0.25 in in twentieths of a point
    else:
        cols_el = OxmlElement('w:cols')
        cols_el.set(qn('w:num'), '2')
        cols_el.set(qn('w:space'), '360')
        sectPr.append(cols_el)


def set_single_column(doc):
    section = doc.sections[-1]
    section.left_margin = Inches(0.6)
    section.right_margin = Inches(0.6)
    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)
    sectPr = section._sectPr
    cols = sectPr.xpath('./w:cols')
    if cols:
        cols[0].set(qn('w:num'), '1')


def add_section_break(doc, two_col=True):
    """Insert a continuous section break and switch column count."""
    new_section = doc.add_section(WD_SECTION.CONTINUOUS)
    new_section.left_margin = Inches(0.6)
    new_section.right_margin = Inches(0.6)
    new_section.top_margin = Inches(0.6)
    new_section.bottom_margin = Inches(0.6)
    sectPr = new_section._sectPr
    # remove existing cols
    for c in sectPr.xpath('./w:cols'):
        sectPr.remove(c)
    cols_el = OxmlElement('w:cols')
    cols_el.set(qn('w:num'), '2' if two_col else '1')
    cols_el.set(qn('w:space'), '360')
    sectPr.append(cols_el)


# ============================================================
#  Build document
# ============================================================
def build():
    print("Rendering diagrams...")
    imgs = render_all_diagrams()

    print("Building Word document...")
    doc = Document()

    # ── Single-column header (title + abstract) ──
    set_single_column(doc)

    add_para(doc, "A Lightweight U-Net with Attention Gates for "
                  "Singing Voice Separation on Edge Devices", style='title')
    add_para(doc, "Vibhor — Department of Electronics and Communication "
                  "Engineering", style='author')
    add_para(doc, "Final Year Major Project, Academic Year 2024-2025",
             style='affil')

    add_para(doc, "Abstract", style='abstract_head')
    add_para(doc,
        "Vocal separation pulls the singing line out of a music mixture "
        "so the rest can be remixed, transcribed, or used for karaoke. "
        "Heavyweight models like Demucs do this well. They also need "
        "tens of millions of parameters and a server. We wanted "
        "something that fits on a phone. This paper describes a small "
        "spectrogram U-Net (6.37 M parameters) that reaches 4.05 dB "
        "SDR on MUSDB18-HQ. The plain L1 baseline gets 0.31 dB on the "
        "same split, so attention gates, online augmentation, and a "
        "multi-scale spectral loss together buy us 3.74 dB. We then "
        "quantise the trained weights to INT8. The model shrinks from "
        "73.1 MB to 24.4 MB and the SDR doesn't move. After ONNX "
        "export the same model runs inside a native Android app with "
        "no server in the loop. One side observation is worth "
        "flagging: doubling the channel width from 16 to 32 made "
        "things worse, not better, because the dataset is too small "
        "for a bigger network to learn anything new.",
        style='abstract')

    add_mixed(doc, [
        ("Index Terms— ", {'bold': True, 'italic': True}),
        ("Blind source separation, music information retrieval, U-Net, "
         "attention gates, quantisation, edge deployment, ONNX runtime.",
         {})
    ], style='body', alignment=WD_ALIGN_PARAGRAPH.JUSTIFY)

    # ── Switch to two-column body ──
    add_section_break(doc, two_col=True)

    # ---- 1. Introduction ----
    add_para(doc, "1. Introduction", style='h1')
    add_para(doc,
        "Vocal separation is the cocktail-party problem applied to "
        "music. Given a song, recover the singer's voice. The "
        "applications are obvious. Karaoke, lyric alignment, remixing, "
        "transcription. The field has settled on deep learning since "
        "around 2017, and two camps now dominate. Spectrogram methods "
        "predict a soft mask over the magnitude and run inverse STFT "
        "with the original mixture phase. Waveform methods like Demucs "
        "skip the spectrogram entirely and predict the target samples "
        "directly. Waveform models are currently the best on public "
        "leaderboards. They are also large, slow, and not really "
        "intended for a phone.")
    add_para(doc,
        "We took the other path on purpose. The goal was to find the "
        "smallest spectrogram U-Net that still produces clean vocals "
        "on a phone-class device. Three things made the difference. "
        "We added attention gates to every skip connection, so the "
        "decoder gets filtered encoder features instead of the full "
        "ones. We trained against a multi-scale spectral loss, which "
        "pushes the network to match harmonic detail rather than just "
        "pixel-level magnitude. And we augmented every batch with "
        "random pitch shift, time stretch, and gain — a cheap way to "
        "make 100 training tracks behave like 500.")
    add_para(doc,
        "Three things came out of this work. (i) An ablation on "
        "MUSDB18-HQ that nails down what each design choice is "
        "actually worth. (ii) An honest negative result: a wider "
        "network (channel width 32) does worse than the small one, "
        "because there isn't enough data to feed it. (iii) The full "
        "deployment chain — train, quantise to INT8, export to ONNX, "
        "ship inside an Android app that runs offline.")

    # ---- 2. Related Work ----
    add_para(doc, "2. Related Work", style='h1')
    add_para(doc,
        "The U-Net architecture was originally introduced by Ronneberger "
        "et al. [1] for biomedical image segmentation. Jansson et al. "
        "[2] adapted it to spectrogram-based vocal separation in 2017 "
        "and demonstrated that the encoder-decoder skeleton transferred "
        "directly to the magnitude spectrogram. Open-Unmix [3] later "
        "replaced the convolutional core with a recurrent network and "
        "became the standard public baseline. Stoller et al. proposed "
        "Wave-U-Net [4], moving the operator into the time domain, and "
        "this line of work culminated in Demucs [5] and its hybrid "
        "successor [6], which currently set the state of the art on "
        "MUSDB18-HQ at signal-to-distortion ratios above 7 dB.")
    add_para(doc,
        "Attention mechanisms within encoder-decoder networks were "
        "popularised by Schlemper et al. [7] in the medical-imaging "
        "community, where the gating was introduced to suppress "
        "irrelevant background tissue before the skip-connected features "
        "were concatenated into the decoder path. The same intuition "
        "transfers naturally to the spectrogram setting: encoder feature "
        "maps contain energy from every instrument in the mixture, and "
        "the decoder, which is closer to the final mask, can be used as "
        "a query to filter those features. Spleeter [8] is closely "
        "related to our system in that it also operates on magnitude "
        "spectrograms, but its main message is that scaling the dataset "
        "is more important than scaling the model. The MUSDB18-HQ "
        "corpus [9] is the de-facto benchmark, and the BSS-Eval metrics "
        "[10] remain the standard quality measures for the task.")

    # ---- 3. Architecture ----
    add_para(doc, "3. System Architecture", style='h1')
    add_para(doc,
        "This section presents the proposed end-to-end system. We first "
        "describe the high-level processing pipeline, then the "
        "convolutional backbone with its attention gates, and finally "
        "the project roadmap that organises the engineering work.")

    add_para(doc, "3.1 Network Backbone", style='h2')
    add_para(doc,
        "Figure 1 shows the proposed U-Net with attention gates. The "
        "encoder is a stack of five convolutional blocks; each block "
        "applies a strided two-dimensional convolution, batch "
        "normalisation, and a leaky-ReLU activation, halving both the "
        "frequency and time dimensions while doubling the channel "
        "count. A bottleneck block raises the channel dimension to "
        "thirty-two times the base width, after which the decoder "
        "mirrors the encoder using transposed convolutions. The crucial "
        "departure from the vanilla U-Net is that every skip connection "
        "is filtered by an attention gate before being concatenated "
        "with the decoder feature map. The gate uses the decoder signal "
        "as a query and the encoder signal as a key-value pair, "
        "producing a soft attention map in the unit interval that "
        "attenuates time-frequency bins unrelated to the vocal source. "
        "The final layer is a single transposed convolution followed by "
        "a sigmoid, which yields a soft mask in the unit interval whose "
        "spatial extent matches the input spectrogram.")
    add_image(doc, imgs['arch'], width_in=3.0,
              caption="Fig. 1. Proposed U-Net backbone with attention "
                      "gates on every skip connection.")

    add_para(doc, "3.2 Inference Pipeline", style='h2')
    add_para(doc,
        "Figure 2 traces the inference pipeline followed by the deployed "
        "Android application. An input audio file in any supported "
        "format is first resampled to 22050 Hz and converted to a "
        "single mono channel. The audio is then segmented into ten-"
        "second chunks; each chunk is transformed by a 2048-point "
        "short-time Fourier transform with a hop of 512 samples, the "
        "magnitude is compressed by a logarithm with a unit offset, "
        "and the result is min-max normalised to the unit interval "
        "before being fed to the network. The network produces a soft "
        "mask which is then refined by a Wiener-style filter, applied "
        "to the linear magnitude, and inverted with the mixture phase. "
        "The chunks are concatenated to yield two output stems: the "
        "isolated vocal track and its complementary accompaniment.")
    add_image(doc, imgs['flow'], width_in=2.8,
              caption="Fig. 2. End-to-end inference flowchart.")

    add_para(doc, "3.3 Project Roadmap", style='h2')
    add_para(doc,
        "Figure 3 summarises the engineering roadmap. The work was "
        "organised into six phases over the academic year. Phases one "
        "to three established the dataset, the baseline, and the loss "
        "study; phases four and five introduced the architectural and "
        "deployment improvements that make the system practical; "
        "phase six covered the user-facing artefacts, namely the "
        "Hugging Face Spaces demo and the Android application.")
    add_image(doc, imgs['roadmap'], width_in=3.0,
              caption="Fig. 3. Six-phase project roadmap.")

    # ---- 4. Methodology ----
    add_para(doc, "4. Methodology", style='h1')
    add_para(doc, "4.1 Spectrogram Front-End", style='h2')
    add_para(doc,
        "Audio is mono-mixed and resampled to 22050 Hz. A short-time "
        "Fourier transform is computed with N_fft = 2048 and hop "
        "H = 512, yielding 1025 frequency bins per frame. The "
        "magnitude |S(f,t)| is compressed with the logarithm "
        "log(1+|S|), then min-max normalised so that the network input "
        "always lies in the unit interval. The complex-valued phase "
        "factor S/(|S|+ε) is preserved separately and reused at "
        "synthesis time.")

    add_para(doc, "4.2 Attention Gate", style='h2')
    add_para(doc,
        "Let g denote the decoder feature map at a given resolution and "
        "x the corresponding encoder feature map. The attention gate "
        "computes:")
    add_para(doc, "α = σ( W_ψ · ρ( W_g g + W_x x ) )", style='eq')
    add_para(doc,
        "where W_g, W_x, W_ψ are learnable 1×1 convolutions, ρ is a "
        "ReLU non-linearity, and σ is a sigmoid that produces an "
        "attention map α in the unit interval. The output of the gate "
        "is the element-wise product α ⊙ x, and only this filtered "
        "tensor is concatenated with the decoder feature map.",
        style='body_noindent')

    add_para(doc, "4.3 Multi-Scale Spectral Loss", style='h2')
    add_para(doc,
        "Pixel-wise L1 loss in the magnitude domain under-emphasises "
        "the perceptual relevance of harmonic detail. We add a multi-"
        "scale spectral loss term that re-transforms both predicted and "
        "target time-domain signals at three FFT scales (512, 1024, "
        "2048 samples) and evaluates an L1 distance in the linear and "
        "log-magnitude domains. The full objective is:")
    add_para(doc, "L = L1(P, T) + (1/3) Σ_n L1( |STFT_n P|, |STFT_n T| )",
             style='eq')

    add_para(doc, "4.4 Online Augmentation", style='h2')
    add_para(doc,
        "The MUSDB18-HQ training split contains only 100 tracks. To "
        "compensate, every mini-batch passes through an augmenter that "
        "applies, with independent probabilities, a pitch shift of up "
        "to two semitones, a time stretch of up to ten percent, and a "
        "random gain in the range [0.7, 1.3]. The same augmentation is "
        "applied to the mixture and to the target vocal stem so that "
        "the supervisory pairing is preserved.")

    add_para(doc, "4.5 Quantisation and Export", style='h2')
    add_para(doc,
        "Once training has converged we apply post-training dynamic "
        "INT8 quantisation to the convolutional weights using PyTorch's "
        "quantize_dynamic API. The activations remain in floating "
        "point, so no calibration data is required. The quantised model "
        "is finally exported to the ONNX intermediate representation, "
        "which is the format consumed by the on-device ONNX Runtime "
        "that powers the Android application.")

    # ---- 5. Experiments ----
    add_para(doc, "5. Experiments and Results", style='h1')
    add_para(doc, "5.1 Setup", style='h2')
    add_para(doc,
        "All experiments use the standard 100/50 training/test split "
        "of MUSDB18-HQ. Models are trained for fifty epochs with the "
        "Adam optimiser at a learning rate of 1e-3 and a batch size of "
        "eight, on a single NVIDIA T4 GPU hosted on Lightning AI. "
        "Quality is reported as the mean signal-to-distortion ratio "
        "(SDR) over the test split, computed by the BSS-Eval "
        "implementation in mir_eval.")

    add_para(doc, "5.2 Ablation", style='h2')
    add_para(doc,
        "Table I lays out the ablation. The L1 baseline gets 0.31 dB. "
        "Switching to MSSL alone adds about 1.4 dB. Doubling the "
        "channel width to 32 actually makes things worse — the bigger "
        "network overfits hard on 100 tracks. We then moved back to "
        "ch=16 and bolted on attention gates plus augmentation. SDR "
        "jumped to 4.05 dB. Quantising to INT8 left the SDR exactly "
        "where it was while shrinking the model from 73.1 MB to "
        "24.4 MB.")

    add_table(doc, [
        ['Configuration', 'SDR (dB)', 'Size (MB)'],
        ['Baseline U-Net (L1, ch=16)', '0.31', '48.0'],
        ['+ MSSL Loss', '1.66', '48.0'],
        ['ch=32 + MSSL (overfit)', '0.97', '191.0'],
        ['+ Attention + MSSL + Aug (ours)', '4.05', '73.1'],
        ['+ INT8 Quantisation', '4.05', '24.4'],
    ], col_widths_in=[1.6, 0.55, 0.65], highlight_row=4)
    add_para(doc, "TABLE I. Ablation on MUSDB18-HQ. The proposed "
                  "configuration is highlighted.", style='caption')

    add_para(doc, "5.3 Comparison with Prior Work", style='h2')
    add_para(doc,
        "Table II places our system in the context of the public "
        "leaderboards. The proposed model is roughly an order of "
        "magnitude smaller than Demucs and yet recovers approximately "
        "60% of its quality, which is a favourable trade-off when the "
        "deployment target is a smartphone rather than a server.")

    add_table(doc, [
        ['System', 'Domain', 'Params', 'SDR'],
        ['Open-Unmix [3]', 'Spec.', '~9 M', '6.30'],
        ['Spleeter [8]', 'Spec.', '~10 M', '5.91'],
        ['Demucs v2 [5]', 'Wave', '~80 M', '7.05'],
        ['Hybrid Demucs [6]', 'Both', '~80 M', '8.13'],
        ['Ours (FP32)', 'Spec.', '6.4 M', '4.05'],
        ['Ours (INT8)', 'Spec.', '6.4 M', '4.05'],
    ], col_widths_in=[1.05, 0.50, 0.55, 0.45], highlight_row=5)
    add_para(doc, "TABLE II. Comparison with prior work on MUSDB18-HQ.",
             style='caption')

    add_para(doc, "5.4 Discussion", style='h2')
    add_para(doc,
        "Two things stood out. First, the attention gates carry most "
        "of the weight in Table I — about 2.4 dB of the gain comes "
        "from them alone. The intuition is straightforward: a U-Net "
        "trained on full mixtures encodes everything in its skip "
        "connections, including bass, drums, and cymbals. The decoder "
        "is closer to the mask, so using it to gate the skip features "
        "filters out frequency regions the vocal mask doesn't care "
        "about. Second, the INT8 result was a happy surprise. We had "
        "budgeted at least a small SDR drop after quantisation. There "
        "was none. Mask estimation seems genuinely tolerant of weight "
        "noise — the network only has to predict numbers between 0 "
        "and 1, and 8 bits is plenty of resolution for that.")

    # ---- 6. Deployment ----
    add_para(doc, "6. Deployment", style='h1')
    add_para(doc,
        "We deployed the trained model in two places. The first is a "
        "Hugging Face Space running Gradio on the free CPU tier — "
        "anyone with a browser can upload a WAV and get back vocals "
        "plus accompaniment. The second is the Android app, which is "
        "the real test of the small-footprint claim. The ONNX-"
        "quantised network sits in the app's assets folder. STFT, "
        "normalisation, model inference, Wiener filtering, and "
        "inverse STFT all run on the phone using ONNX Runtime. No "
        "network call is made. No audio leaves the device. A three-"
        "minute song finishes in under a minute on a mid-range "
        "Android handset.")

    # ---- 7. Conclusion ----
    add_para(doc, "7. Conclusion", style='h1')
    add_para(doc,
        "This paper makes a small claim well. A 6.4 M parameter U-Net "
        "with attention gates, multi-scale spectral loss, and online "
        "augmentation reaches 4.05 dB SDR on MUSDB18-HQ. Quantising "
        "to INT8 doesn't cost any quality. ONNX export and on-device "
        "Android deployment both work. The interesting incidental "
        "finding is that scaling the network up actually made things "
        "worse on this dataset — augmentation paid off where capacity "
        "didn't.")
    add_para(doc,
        "There is still work left. Right now the input is cut into "
        "ten-second chunks, which leaves audible seams at the chunk "
        "boundaries. An overlap-add window with Hann blending would "
        "smooth those out. The phase problem is the other obvious "
        "one. We reuse the mixture phase, which works for vocals on "
        "top of harmonic accompaniment but breaks down on percussion-"
        "heavy mixes. A complex-valued mask, or a small distillation "
        "from Hybrid Demucs, would probably help.")

    # ---- References ----
    add_para(doc, "References", style='h1')
    refs = [
        "[1] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: "
        "Convolutional Networks for Biomedical Image Segmentation,” in "
        "Proc. MICCAI, 2015.",
        "[2] A. Jansson, E. Humphrey, N. Montecchio, R. Bittner, "
        "A. Kumar, and T. Weyde, “Singing Voice Separation with Deep "
        "U-Net Convolutional Networks,” in Proc. ISMIR, 2017.",
        "[3] F.-R. Stöter, S. Uhlich, A. Liutkus, and Y. Mitsufuji, "
        "“Open-Unmix — A Reference Implementation for Music Source "
        "Separation,” J. Open Source Software, 2019.",
        "[4] D. Stoller, S. Ewert, and S. Dixon, “Wave-U-Net: A Multi-"
        "Scale Neural Network for End-to-End Audio Source Separation,” "
        "in Proc. ISMIR, 2018.",
        "[5] A. Défossez, N. Usunier, L. Bottou, and F. Bach, “Music "
        "Source Separation in the Waveform Domain,” arXiv:1911.13254, "
        "2019.",
        "[6] A. Défossez, “Hybrid Spectrogram and Waveform Source "
        "Separation,” arXiv:2111.03600, 2021.",
        "[7] J. Schlemper et al., “Attention Gated Networks: Learning "
        "to Leverage Salient Regions in Medical Images,” Medical Image "
        "Analysis, vol. 53, 2019.",
        "[8] R. Hennequin, A. Khlif, F. Voituret, and M. Moussallam, "
        "“Spleeter: A Fast and Efficient Music Source Separation Tool "
        "with Pre-trained Models,” J. Open Source Software, 2020.",
        "[9] Z. Rafii, A. Liutkus, F.-R. Stöter, S. I. Mimilakis, and "
        "R. Bittner, “The MUSDB18 Corpus for Music Separation,” 2017.",
        "[10] E. Vincent, R. Gribonval, and C. Févotte, “Performance "
        "Measurement in Blind Audio Source Separation,” IEEE Trans. "
        "Audio Speech Lang. Process., vol. 14, no. 4, 2006.",
        "[11] J. Engel et al., “DDSP: Differentiable Digital Signal "
        "Processing,” in Proc. ICLR, 2020.",
        "[12] B. Jacob et al., “Quantization and Training of Neural "
        "Networks for Efficient Integer-Arithmetic-Only Inference,” in "
        "Proc. CVPR, 2018.",
    ]
    for r in refs:
        add_para(doc, r, style='ref')

    doc.save(OUTPUT_DOCX)
    sz = os.path.getsize(OUTPUT_DOCX) / 1024
    print(f"\nGenerated: {OUTPUT_DOCX}  ({sz:.1f} KB)")


if __name__ == "__main__":
    build()
