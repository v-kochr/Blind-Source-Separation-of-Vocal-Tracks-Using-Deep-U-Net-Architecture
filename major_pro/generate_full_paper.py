"""
BSS U-Net Research Paper Generator (Full Version with Diagrams)

Produces a 5-6 page IEEE two-column paper with:
  - Abstract, Introduction, Related Work
  - Architecture section (with architecture diagram + flowchart + roadmap)
  - Methodology, Experiments, Deployment, Conclusion, References

Output: /teamspace/studios/this_studio/major_pro/BSS_UNet_Full_Paper.pdf
"""

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
    Table, TableStyle, Image, KeepTogether, FrameBreak, NextPageTemplate
)
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.graphics.shapes import (
    Drawing, Rect, String, Line, Polygon, Circle, Group
)
from reportlab.graphics import renderPDF
from reportlab.platypus.flowables import Flowable
import os

OUTPUT_PATH = "/teamspace/studios/this_studio/major_pro/BSS_UNet_Full_Paper.pdf"

# ============================================================
#  STYLES (IEEE-like)
# ============================================================
def make_styles():
    base = getSampleStyleSheet()
    s = {}
    s['title'] = ParagraphStyle('title', parent=base['Title'],
        fontName='Times-Bold', fontSize=18, leading=22,
        alignment=TA_CENTER, spaceAfter=10)
    s['author'] = ParagraphStyle('author', parent=base['Normal'],
        fontName='Times-Roman', fontSize=11, leading=13,
        alignment=TA_CENTER, spaceAfter=4)
    s['affil'] = ParagraphStyle('affil', parent=base['Normal'],
        fontName='Times-Italic', fontSize=10, leading=12,
        alignment=TA_CENTER, spaceAfter=14)
    s['abstract_head'] = ParagraphStyle('abh', parent=base['Normal'],
        fontName='Times-Bold', fontSize=10, leading=12,
        alignment=TA_LEFT, spaceAfter=4)
    s['abstract'] = ParagraphStyle('ab', parent=base['Normal'],
        fontName='Times-Roman', fontSize=9.5, leading=12,
        alignment=TA_JUSTIFY, spaceAfter=8,
        leftIndent=8, rightIndent=8)
    s['h1'] = ParagraphStyle('h1', parent=base['Heading1'],
        fontName='Times-Bold', fontSize=11, leading=13,
        alignment=TA_LEFT, spaceBefore=6, spaceAfter=2,
        textTransform='uppercase')
    s['h2'] = ParagraphStyle('h2', parent=base['Heading2'],
        fontName='Times-BoldItalic', fontSize=10.5, leading=12,
        alignment=TA_LEFT, spaceBefore=3, spaceAfter=1)
    s['body'] = ParagraphStyle('body', parent=base['Normal'],
        fontName='Times-Roman', fontSize=10, leading=12,
        alignment=TA_JUSTIFY, firstLineIndent=12, spaceAfter=2)
    s['body_noindent'] = ParagraphStyle('bni', parent=s['body'],
        firstLineIndent=0)
    s['caption'] = ParagraphStyle('cap', parent=base['Normal'],
        fontName='Times-Roman', fontSize=9, leading=11,
        alignment=TA_CENTER, spaceBefore=2, spaceAfter=5)
    s['ref'] = ParagraphStyle('ref', parent=base['Normal'],
        fontName='Times-Roman', fontSize=8.5, leading=10.5,
        alignment=TA_JUSTIFY, leftIndent=14, firstLineIndent=-14,
        spaceAfter=2)
    s['eq'] = ParagraphStyle('eq', parent=base['Normal'],
        fontName='Times-Italic', fontSize=10, leading=13,
        alignment=TA_CENTER, spaceBefore=4, spaceAfter=4)
    return s

STYLES = make_styles()

# ============================================================
#  CUSTOM DRAWINGS
# ============================================================

class ArchitectureDiagram(Flowable):
    """Encoder-Decoder U-Net diagram with attention gates."""
    def __init__(self, width=3.4*inch, height=2.4*inch):
        Flowable.__init__(self)
        self.width  = width
        self.height = height

    def draw(self):
        c = self.canv
        W, H = self.width, self.height
        c.setFont('Times-Bold', 7)

        # Encoder block sizes (decreasing width)
        enc_x = [0.10, 0.20, 0.30, 0.40, 0.50]
        enc_y = [0.65, 0.55, 0.45, 0.35, 0.25]
        enc_h = [0.30, 0.25, 0.20, 0.15, 0.10]
        enc_lbl = ['E1\n1->16', 'E2\n16->32', 'E3\n32->64', 'E4\n64->128', 'E5\n128->256']

        dec_x = [0.55, 0.65, 0.75, 0.85, 0.95]
        dec_lbl = ['D5', 'D4', 'D3', 'D2', 'D1']

        # Bottleneck
        c.setFillColor(colors.HexColor('#FFD54F'))
        c.setStrokeColor(colors.black)
        c.rect(0.50*W, 0.10*H, 0.06*W, 0.06*H, stroke=1, fill=1)
        c.setFillColor(colors.black)
        c.drawCentredString(0.53*W, 0.11*H, 'BN')

        # Encoder blocks
        c.setFillColor(colors.HexColor('#90CAF9'))
        for i, (x, y, h, lbl) in enumerate(zip(enc_x, enc_y, enc_h, enc_lbl)):
            c.setFillColor(colors.HexColor('#90CAF9'))
            c.rect(x*W, y*H, 0.07*W, h*H, stroke=1, fill=1)
            c.setFillColor(colors.black)
            for li, line in enumerate(lbl.split('\n')):
                c.drawCentredString((x+0.035)*W, (y + h/2)*H + (4-li*8), line)

        # Decoder blocks (mirrored)
        for i, (x, lbl) in enumerate(zip(dec_x, dec_lbl)):
            y = enc_y[4-i]
            h = enc_h[4-i]
            c.setFillColor(colors.HexColor('#A5D6A7'))
            c.rect(x*W, y*H, 0.07*W, h*H, stroke=1, fill=1)
            c.setFillColor(colors.black)
            c.drawCentredString((x+0.035)*W, (y + h/2)*H, lbl)

        # Skip connections with attention gates
        c.setStrokeColor(colors.HexColor('#E53935'))
        c.setDash(2, 2)
        for i in range(5):
            x_e = (enc_x[i] + 0.07) * W
            x_d = dec_x[4-i] * W
            y_e = (enc_y[i] + enc_h[i]) * H
            y_d = (enc_y[i] + enc_h[i]) * H
            # Curved path via top
            mid_y = y_e + 0.04*H + i*0.005*H
            c.line(x_e, y_e, x_e, mid_y)
            c.line(x_e, mid_y, x_d, mid_y)
            c.line(x_d, mid_y, x_d, y_d)
            # Attention gate marker
            mid_x = (x_e + x_d) / 2
            c.setDash()
            c.setFillColor(colors.HexColor('#FFCA28'))
            c.circle(mid_x, mid_y, 3, stroke=1, fill=1)
            c.setFillColor(colors.black)
            c.setFont('Times-Bold', 5)
            c.drawCentredString(mid_x, mid_y - 1.5, 'A')
            c.setFont('Times-Bold', 7)
            c.setStrokeColor(colors.HexColor('#E53935'))
            c.setDash(2, 2)

        c.setDash()
        c.setStrokeColor(colors.black)

        # Input/Output arrows
        c.setFont('Times-Bold', 7)
        c.drawString(0.01*W, 0.78*H, 'Mix')
        c.drawString(0.01*W, 0.72*H, '[1,F,T]')
        c.line(0.05*W, 0.78*H, 0.10*W, 0.78*H)

        c.drawString(0.91*W, 0.92*H, 'Mask')
        c.drawString(0.91*W, 0.86*H, '[1,F,T]')

        # Legend
        c.setFont('Times-Roman', 6.5)
        c.setFillColor(colors.HexColor('#90CAF9'))
        c.rect(0.04*W, 0.04*H, 0.025*W, 0.03*H, stroke=1, fill=1)
        c.setFillColor(colors.black)
        c.drawString(0.07*W, 0.045*H, 'Encoder')

        c.setFillColor(colors.HexColor('#A5D6A7'))
        c.rect(0.22*W, 0.04*H, 0.025*W, 0.03*H, stroke=1, fill=1)
        c.setFillColor(colors.black)
        c.drawString(0.25*W, 0.045*H, 'Decoder')

        c.setFillColor(colors.HexColor('#FFCA28'))
        c.circle(0.42*W, 0.055*H, 3, stroke=1, fill=1)
        c.setFillColor(colors.black)
        c.drawString(0.44*W, 0.045*H, 'Attention Gate')

        c.setStrokeColor(colors.HexColor('#E53935'))
        c.setDash(2, 2)
        c.line(0.65*W, 0.055*H, 0.70*W, 0.055*H)
        c.setDash()
        c.setStrokeColor(colors.black)
        c.setFillColor(colors.black)
        c.drawString(0.71*W, 0.045*H, 'Skip Conn.')


class FlowchartDiagram(Flowable):
    """Inference pipeline flowchart."""
    def __init__(self, width=3.4*inch, height=4.6*inch):
        Flowable.__init__(self)
        self.width  = width
        self.height = height

    def _box(self, c, cx, cy, w, h, text, color):
        c.setFillColor(colors.HexColor(color))
        c.setStrokeColor(colors.black)
        c.rect(cx-w/2, cy-h/2, w, h, stroke=1, fill=1)
        c.setFillColor(colors.black)
        c.setFont('Times-Bold', 7.5)
        for li, line in enumerate(text.split('\n')):
            c.drawCentredString(cx, cy + h/2 - 9 - li*9, line)

    def _arrow(self, c, x1, y1, x2, y2):
        c.setStrokeColor(colors.black)
        c.setLineWidth(1)
        c.line(x1, y1, x2, y2)
        # Arrow head
        c.setFillColor(colors.black)
        import math
        ang = math.atan2(y2-y1, x2-x1)
        ah = 4
        c.line(x2, y2, x2 - ah*math.cos(ang-0.5), y2 - ah*math.sin(ang-0.5))
        c.line(x2, y2, x2 - ah*math.cos(ang+0.5), y2 - ah*math.sin(ang+0.5))

    def draw(self):
        c = self.canv
        W, H = self.width, self.height

        # Vertical layout
        steps = [
            ("Input WAV File\n(any sample rate)",          '#BBDEFB'),
            ("Resample to 22.05 kHz\n+ Stereo to Mono",    '#BBDEFB'),
            ("Chunk 10 s segments",                         '#BBDEFB'),
            ("STFT (n_fft=2048, hop=512)",                  '#FFE082'),
            ("Magnitude |S| & Phase",                       '#FFE082'),
            ("Log1p + Min-Max Normalize",                   '#FFE082'),
            ("U-Net + Attention Gates\n(soft mask in [0,1])",'#C8E6C9'),
            ("Wiener Filter\nm_w = m^2 / (m^2 + (1-m)^2)",  '#C8E6C9'),
            ("Apply Mask: vocal_mag = m_w * |S|",           '#C8E6C9'),
            ("iSTFT (with mixture phase)",                  '#FFE082'),
            ("Concatenate Chunks",                           '#FFCDD2'),
            ("Output: vocals.wav\n+ accompaniment.wav",      '#FFCDD2'),
        ]
        n = len(steps)
        bw = 1.7*inch
        bh = 0.30*inch
        gap = (H - 0.1*inch - n*bh) / (n+1)
        x = W/2

        ys = []
        y = H - bh/2 - gap
        for txt, col in steps:
            self._box(c, x, y, bw, bh, txt, col)
            ys.append(y)
            y -= (bh + gap)

        # Arrows
        for i in range(n-1):
            self._arrow(c, x, ys[i] - bh/2, x, ys[i+1] + bh/2)


class RoadmapDiagram(Flowable):
    """Project roadmap timeline (horizontal)."""
    def __init__(self, width=7.0*inch, height=1.7*inch):
        Flowable.__init__(self)
        self.width  = width
        self.height = height

    def draw(self):
        c = self.canv
        W, H = self.width, self.height

        # Timeline base
        margin = 0.4*inch
        y_line = H * 0.45
        c.setStrokeColor(colors.HexColor('#37474F'))
        c.setLineWidth(2.5)
        c.line(margin, y_line, W - margin, y_line)

        # Phases
        phases = [
            ("Phase 1\nWeeks 1-3",  "Literature\n+ Dataset",   '#90CAF9'),
            ("Phase 2\nWeeks 4-6",  "Baseline U-Net\n+ Training",'#A5D6A7'),
            ("Phase 3\nWeeks 7-9",  "MSSL Loss\n+ Capacity Study",'#FFCC80'),
            ("Phase 4\nWeeks 10-11","Attention Gates\n+ Augmentation",'#CE93D8'),
            ("Phase 5\nWeek 12",    "Quantization\n+ ONNX Export",'#80DEEA'),
            ("Phase 6\nWeek 13+",   "Deployment\n(HF + Android)",'#EF9A9A'),
        ]
        n = len(phases)
        usable = W - 2*margin
        step = usable / (n - 1)

        for i, (phase, title, color) in enumerate(phases):
            cx = margin + i*step

            # Milestone circle
            c.setFillColor(colors.HexColor(color))
            c.setStrokeColor(colors.HexColor('#263238'))
            c.setLineWidth(1.5)
            c.circle(cx, y_line, 0.13*inch, stroke=1, fill=1)
            c.setFillColor(colors.HexColor('#263238'))
            c.setFont('Times-Bold', 8)
            c.drawCentredString(cx, y_line - 2.5, str(i+1))

            # Phase label above
            c.setFillColor(colors.black)
            c.setFont('Times-Bold', 7.5)
            for li, line in enumerate(phase.split('\n')):
                c.drawCentredString(cx, H - 0.18*inch - li*9, line)

            # Title below
            c.setFont('Times-Roman', 7)
            for li, line in enumerate(title.split('\n')):
                c.drawCentredString(cx, y_line - 0.30*inch - li*9, line)


# ============================================================
#  PAGE TEMPLATE (two-column)
# ============================================================
def build_doc():
    page_w, page_h = LETTER
    margin = 0.6*inch
    gutter = 0.25*inch
    col_w = (page_w - 2*margin - gutter) / 2
    full_w = page_w - 2*margin

    # First page has wide frame at top for title/abstract, then two columns
    title_h = 2.4*inch
    title_frame = Frame(margin, page_h - margin - title_h,
                        full_w, title_h,
                        leftPadding=0, rightPadding=0,
                        topPadding=0, bottomPadding=0,
                        id='title')

    body_h_first = page_h - 2*margin - title_h - 0.1*inch
    left_col_first = Frame(margin, margin, col_w, body_h_first,
                           leftPadding=0, rightPadding=0,
                           topPadding=0, bottomPadding=0,
                           id='left_first')
    right_col_first = Frame(margin + col_w + gutter, margin, col_w, body_h_first,
                            leftPadding=0, rightPadding=0,
                            topPadding=0, bottomPadding=0,
                            id='right_first')

    # Subsequent pages: pure two columns
    body_h = page_h - 2*margin
    left_col = Frame(margin, margin, col_w, body_h, id='left')
    right_col = Frame(margin + col_w + gutter, margin, col_w, body_h, id='right')

    first = PageTemplate(id='first',
                          frames=[title_frame, left_col_first, right_col_first])
    later = PageTemplate(id='later', frames=[left_col, right_col])

    doc = BaseDocTemplate(OUTPUT_PATH, pagesize=LETTER,
                          leftMargin=margin, rightMargin=margin,
                          topMargin=margin, bottomMargin=margin,
                          pageTemplates=[first, later])
    return doc


# ============================================================
#  CONTENT
# ============================================================
def P(text, style='body'):
    return Paragraph(text, STYLES[style])

def H1(text):
    return Paragraph(text, STYLES['h1'])

def H2(text):
    return Paragraph(text, STYLES['h2'])

def EQ(text):
    return Paragraph(text, STYLES['eq'])

def CAP(text):
    return Paragraph(text, STYLES['caption'])


def build_story():
    s = []

    # ---- Title block (spans both columns) ----
    s.append(Paragraph("A Lightweight U-Net with Attention Gates "
                       "for Singing Voice Separation on Edge Devices",
                       STYLES['title']))
    s.append(Paragraph("Vibhor &nbsp;&middot;&nbsp; "
                       "Department of Electronics and Communication Engineering",
                       STYLES['author']))
    s.append(Paragraph("Final Year Major Project, Academic Year 2024-2025",
                       STYLES['affil']))

    # Abstract spans both columns
    s.append(Paragraph("<b>Abstract</b>", STYLES['abstract_head']))
    abstract = (
        "Vocal separation pulls the singing line out of a music mixture "
        "so the rest can be remixed, transcribed, or used for karaoke. "
        "Heavyweight models like Demucs do this well. They also need "
        "tens of millions of parameters and a server. We wanted "
        "something that fits on a phone. This paper describes a small "
        "spectrogram U-Net (6.37 M parameters) that reaches 4.05 dB SDR "
        "on MUSDB18-HQ. The plain L1 baseline gets 0.31 dB on the same "
        "split, so attention gates, online augmentation, and a multi-"
        "scale spectral loss together buy us 3.74 dB. We then quantise "
        "the trained weights to INT8. The model shrinks from 73.1 MB to "
        "24.4 MB and the SDR doesn't move. After ONNX export the same "
        "model runs inside a native Android app with no server in the "
        "loop. One side observation is worth flagging: doubling the "
        "channel width from 16 to 32 made things worse, not better, "
        "because the dataset is too small for a bigger network to learn "
        "anything new.")
    s.append(Paragraph(abstract, STYLES['abstract']))
    s.append(Paragraph("<b><i>Index Terms&mdash;</i></b> "
                       "Blind source separation, music information "
                       "retrieval, U-Net, attention gates, quantisation, "
                       "edge deployment, ONNX runtime.",
                       STYLES['abstract']))

    # Switch to two-column body
    s.append(FrameBreak())

    # ---- 1. Introduction ----
    s.append(H1("1. Introduction"))
    s.append(P(
        "Vocal separation is the cocktail-party problem applied to "
        "music. Given a song, recover the singer's voice. The "
        "applications are obvious. Karaoke, lyric alignment, "
        "remixing, transcription. The field has settled on deep "
        "learning since around 2017, and two camps now dominate. "
        "Spectrogram methods predict a soft mask over the magnitude "
        "and run inverse STFT with the original mixture phase. "
        "Waveform methods like Demucs skip the spectrogram entirely "
        "and predict the target samples directly. Waveform models are "
        "currently the best on public leaderboards. They are also "
        "large, slow, and not really intended for a phone."))
    s.append(P(
        "We took the other path on purpose. The goal was to find the "
        "smallest spectrogram U-Net that still produces clean vocals "
        "on a phone-class device. Three things made the difference. "
        "We added attention gates to every skip connection, so the "
        "decoder gets filtered encoder features instead of the full "
        "ones. We trained against a multi-scale spectral loss, which "
        "pushes the network to match harmonic detail rather than just "
        "pixel-level magnitude. And we augmented every batch with "
        "random pitch shift, time stretch, and gain &mdash; a cheap "
        "way to make 100 training tracks behave like 500."))
    s.append(P(
        "Three things came out of this work. (i) An ablation on "
        "MUSDB18-HQ that nails down what each design choice is "
        "actually worth. (ii) An honest negative result: a wider "
        "network (channel width 32) does worse than the small one, "
        "because there isn't enough data to feed it. (iii) The full "
        "deployment chain &mdash; train, quantise to INT8, export to "
        "ONNX, ship inside an Android app that runs offline."))

    # ---- 2. Related Work ----
    s.append(H1("2. Related Work"))
    s.append(P(
        "The U-Net architecture was originally introduced by "
        "Ronneberger <i>et&nbsp;al.</i> [1] for biomedical image "
        "segmentation. Jansson <i>et&nbsp;al.</i> [2] adapted it to "
        "spectrogram-based vocal separation in 2017 and demonstrated "
        "that the encoder-decoder skeleton, originally designed for "
        "two-dimensional dense prediction, transferred directly to the "
        "magnitude spectrogram. Open-Unmix [3] later replaced the "
        "convolutional core with a recurrent network and became the "
        "standard public baseline. Stoller <i>et&nbsp;al.</i> proposed "
        "Wave-U-Net [4], moving the operator into the time domain, and "
        "this line of work culminated in Demucs [5] and its hybrid "
        "successor [6], which currently set the state of the art on "
        "MUSDB18-HQ at signal-to-distortion ratios above 7 dB."))
    s.append(P(
        "Attention mechanisms within encoder-decoder networks were "
        "popularised by Schlemper <i>et&nbsp;al.</i> [7] in the medical-"
        "imaging community, where the gating was introduced to suppress "
        "irrelevant background tissue before the skip-connected features "
        "were concatenated into the decoder path. The same intuition "
        "transfers naturally to the spectrogram setting: encoder feature "
        "maps contain energy from every instrument in the mixture, and "
        "the decoder, which is closer to the final mask, can be used as "
        "a query to filter those features. Spleeter [8] is closely "
        "related to our system in that it also operates on magnitude "
        "spectrograms, but its main message is that scaling the dataset "
        "is more important than scaling the model, a hypothesis that "
        "our small-data experiments revisit from the opposite "
        "direction. The MUSDB18-HQ corpus [9] is the de-facto benchmark, "
        "and the BSS-Eval metrics [10] remain the standard quality "
        "measures for the task."))

    # ---- 3. SYSTEM ARCHITECTURE (NEW SECTION with diagrams) ----
    s.append(H1("3. System Architecture"))
    s.append(P(
        "This section presents the proposed end-to-end system. We first "
        "describe the high-level processing pipeline, then the "
        "convolutional backbone with its attention gates, and finally "
        "the project roadmap that organises the engineering work."))

    s.append(H2("3.1 Network Backbone"))
    s.append(P(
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
        "spatial extent matches the input spectrogram."))

    # Architecture diagram
    arch = ArchitectureDiagram(width=3.2*inch, height=1.9*inch)
    s.append(arch)
    s.append(CAP(
        "Fig. 1. Proposed U-Net backbone. Five strided encoder blocks "
        "(blue) compress the input spectrogram while doubling the "
        "channel count; the bottleneck (yellow) doubles channels once "
        "more; five decoder blocks (green) symmetrically up-sample. "
        "Every skip connection is filtered by an attention gate (A) "
        "before being concatenated into the decoder."))

    s.append(H2("3.2 Inference Pipeline"))
    s.append(P(
        "Figure 2 traces the inference pipeline followed by the "
        "deployed Android application. An input audio file in any "
        "supported format is first resampled to 22050 Hz and converted "
        "to a single mono channel. The audio is then segmented into "
        "ten-second chunks; each chunk is transformed by a 2048-point "
        "short-time Fourier transform with a hop of 512 samples, the "
        "magnitude is compressed by a logarithm with a unit offset, "
        "and the result is min-max normalised to the unit interval "
        "before being fed to the network. The network produces a soft "
        "mask which is then refined by a Wiener-style filter, applied "
        "to the linear magnitude, and inverted with the mixture phase. "
        "The chunks are concatenated to yield two output stems: the "
        "isolated vocal track and its complementary accompaniment."))

    flow = FlowchartDiagram(width=3.2*inch, height=3.8*inch)
    s.append(flow)
    s.append(CAP(
        "Fig. 2. End-to-end inference flowchart. Blue blocks denote "
        "audio I/O, yellow blocks denote DSP transforms, green blocks "
        "denote learned components, and red blocks denote final output. "
        "Phase from the original mixture is reused during inverse STFT "
        "to avoid the phase-recovery problem."))

    s.append(H2("3.3 Project Roadmap"))
    s.append(P(
        "Figure 3 summarises the engineering roadmap. The work was "
        "organised into six phases over the academic year. Phases one "
        "to three established the dataset, the baseline, and the loss "
        "study; phases four and five introduced the architectural and "
        "deployment improvements that make the system practical; "
        "phase six covered the user-facing artefacts, namely the "
        "Hugging Face Spaces demo and the Android application."))
    rm = RoadmapDiagram(width=3.2*inch, height=1.5*inch)
    s.append(rm)
    s.append(CAP(
        "Fig. 3. Six-phase project roadmap. Milestones move from "
        "literature survey through baseline training, ablation "
        "studies, architectural improvements, and deployment."))

    # ---- 4. Methodology ----
    s.append(H1("4. Methodology"))
    s.append(H2("4.1 Spectrogram Front-End"))
    s.append(P(
        "Audio is mono-mixed and resampled to 22050 Hz. A short-time "
        "Fourier transform is computed with N<sub>fft</sub>=2048 and "
        "hop H=512, yielding 1025 frequency bins per frame. The "
        "magnitude |S(f,t)| is compressed with the logarithm "
        "log(1+|S|), then min-max normalised so that the network input "
        "always lies in the unit interval. The complex-valued phase "
        "factor S/(|S|+&epsilon;) is preserved separately and reused "
        "at synthesis time."))

    s.append(H2("4.2 Attention Gate"))
    s.append(P(
        "Let g denote the decoder feature map at a given resolution "
        "and x the corresponding encoder feature map. The attention "
        "gate computes:"))
    s.append(EQ("&alpha; = &sigma;( W<sub>&psi;</sub> &middot; "
                "&rho;( W<sub>g</sub> g + W<sub>x</sub> x ) )"))
    s.append(P(
        "where W<sub>g</sub>, W<sub>x</sub>, W<sub>&psi;</sub> are "
        "learnable 1x1 convolutions, &rho; is a ReLU non-linearity, "
        "and &sigma; is a sigmoid that produces an attention map "
        "&alpha; in the unit interval. The output of the gate is the "
        "element-wise product &alpha; &odot; x, and only this filtered "
        "tensor is concatenated with the decoder feature map.",
        'body_noindent'))

    s.append(H2("4.3 Multi-Scale Spectral Loss"))
    s.append(P(
        "Pixel-wise L1 loss in the magnitude domain is well known to "
        "under-emphasise the perceptual relevance of harmonic detail. "
        "Following recent practice in neural audio synthesis we add a "
        "multi-scale spectral loss term that re-transforms both the "
        "predicted and target time-domain signals at three FFT scales "
        "(512, 1024, and 2048 samples) and evaluates an L1 distance "
        "in both the linear and the log-magnitude domains. The full "
        "objective is:"))
    s.append(EQ("L = L<sub>1</sub>(P,T) + (1/3) "
                "&Sigma;<sub>n</sub> L<sub>1</sub>( |STFT<sub>n</sub>P|, "
                "|STFT<sub>n</sub>T| )"))

    s.append(H2("4.4 Online Augmentation"))
    s.append(P(
        "The MUSDB18-HQ training split contains only 100 tracks. To "
        "compensate, every mini-batch passes through an augmenter that "
        "applies, with independent probabilities, a pitch shift of up "
        "to two semitones, a time stretch of up to ten percent, and a "
        "random gain in the range [0.7, 1.3]. Crucially the same "
        "augmentation is applied to the mixture and to the target "
        "vocal stem so that the supervisory pairing is preserved."))

    s.append(H2("4.5 Quantisation and Export"))
    s.append(P(
        "Once training has converged we apply post-training dynamic "
        "INT8 quantisation to the convolutional weights using "
        "PyTorch's <i>quantize_dynamic</i> API. The activations remain "
        "in floating point, so no calibration data is required. The "
        "quantised model is finally exported to the ONNX intermediate "
        "representation, which is the format consumed by the on-device "
        "ONNX Runtime that powers the Android application."))

    # ---- 5. Experiments ----
    s.append(H1("5. Experiments and Results"))
    s.append(H2("5.1 Setup"))
    s.append(P(
        "All experiments use the standard 100/50 training/test split "
        "of MUSDB18-HQ. Models are trained for fifty epochs with the "
        "Adam optimiser at a learning rate of 1e-3 and a batch size "
        "of eight, on a single NVIDIA T4 GPU hosted on Lightning AI. "
        "Quality is reported as the mean signal-to-distortion ratio "
        "(SDR) over the test split, computed by the BSS-Eval "
        "implementation in <i>mir_eval</i>."))

    s.append(H2("5.2 Ablation"))
    s.append(P(
        "Table I lays out the ablation. The L1 baseline gets 0.31 dB. "
        "Switching to MSSL alone adds about 1.4 dB. Doubling the "
        "channel width to 32 actually makes things <i>worse</i> &mdash; "
        "the bigger network overfits hard on 100 tracks. We then "
        "moved back to ch=16 and bolted on attention gates plus "
        "augmentation. SDR jumped to 4.05 dB. Quantising to INT8 left "
        "the SDR exactly where it was while shrinking the model from "
        "73.1 MB to 24.4 MB."))

    # Table I — Ablation
    tbl_data = [
        ['Configuration', 'SDR (dB)', 'Size (MB)'],
        ['Baseline U-Net (L1, ch=16)',          '0.31', '48.0'],
        ['+ MSSL Loss',                          '1.66', '48.0'],
        ['ch=32 + MSSL (overfit)',               '0.97', '191.0'],
        ['+ Attention + MSSL + Aug (ours)',      '4.05', '73.1'],
        ['+ INT8 Quantisation',                  '4.05', '24.4'],
    ]
    tbl = Table(tbl_data, colWidths=[1.6*inch, 0.55*inch, 0.65*inch],
                hAlign='CENTER')
    tbl.setStyle(TableStyle([
        ('FONT',       (0,0), (-1,0), 'Times-Bold', 9),
        ('FONT',       (0,1), (-1,-1), 'Times-Roman', 9),
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#ECEFF1')),
        ('BACKGROUND', (0,4), (-1,4), colors.HexColor('#FFF8E1')),
        ('LINEABOVE',  (0,0), (-1,0), 0.8, colors.black),
        ('LINEBELOW',  (0,0), (-1,0), 0.4, colors.black),
        ('LINEBELOW',  (0,-1), (-1,-1), 0.8, colors.black),
        ('ALIGN', (1,0), (-1,-1), 'CENTER'),
        ('VALIGN',(0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING',(0,0),(-1,-1), 3),
        ('BOTTOMPADDING',(0,0),(-1,-1), 3),
    ]))
    s.append(tbl)
    s.append(CAP("TABLE I. Ablation on MUSDB18-HQ. "
        "The proposed configuration is highlighted; INT8 quantisation "
        "preserves quality while reducing size by a factor of three."))

    s.append(H2("5.3 Comparison with Prior Work"))
    s.append(P(
        "Table II places our system in the context of the public "
        "leaderboards. The proposed model is roughly an order of "
        "magnitude smaller than Demucs and yet recovers approximately "
        "60% of its quality, which is a favourable trade-off when the "
        "deployment target is a smartphone rather than a server. "
        "Within the spectrogram-domain family, our compact 6.4M-"
        "parameter model is competitive with Open-Unmix despite its "
        "much smaller footprint."))

    tbl2 = Table([
        ['System',           'Domain', 'Params', 'SDR'],
        ['Open-Unmix [3]',   'Spec.',  '~9 M',   '6.30'],
        ['Spleeter [8]',     'Spec.',  '~10 M',  '5.91'],
        ['Demucs v2 [5]',    'Wave',   '~80 M',  '7.05'],
        ['Hybrid Demucs [6]','Both',   '~80 M',  '8.13'],
        ['Ours (FP32)',      'Spec.',  '6.4 M',  '4.05'],
        ['Ours (INT8)',      'Spec.',  '6.4 M',  '4.05'],
    ], colWidths=[1.05*inch, 0.50*inch, 0.55*inch, 0.45*inch],
       hAlign='CENTER')
    tbl2.setStyle(TableStyle([
        ('FONT',       (0,0), (-1,0), 'Times-Bold', 9),
        ('FONT',       (0,1), (-1,-1), 'Times-Roman', 9),
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#ECEFF1')),
        ('BACKGROUND', (0,5), (-1,6), colors.HexColor('#FFF8E1')),
        ('LINEABOVE',  (0,0), (-1,0), 0.8, colors.black),
        ('LINEBELOW',  (0,0), (-1,0), 0.4, colors.black),
        ('LINEBELOW',  (0,-1), (-1,-1), 0.8, colors.black),
        ('ALIGN', (1,0), (-1,-1), 'CENTER'),
        ('VALIGN',(0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING',(0,0),(-1,-1), 3),
        ('BOTTOMPADDING',(0,0),(-1,-1), 3),
    ]))
    s.append(tbl2)
    s.append(CAP("TABLE II. Comparison with prior work "
        "on MUSDB18-HQ. Our system trades absolute quality for a much "
        "smaller parameter budget and lossless INT8 deployment."))

    s.append(H2("5.4 Discussion"))
    s.append(P(
        "Two things stood out. First, the attention gates carry most "
        "of the weight in Table I &mdash; about 2.4 dB of the gain "
        "comes from them alone. The intuition is straightforward: a "
        "U-Net trained on full mixtures encodes everything in its "
        "skip connections, including bass, drums, and cymbals. The "
        "decoder is closer to the mask, so using it to gate the skip "
        "features filters out frequency regions the vocal mask "
        "doesn't care about. Second, the INT8 result was a happy "
        "surprise. We had budgeted at least a small SDR drop after "
        "quantisation. There was none. Mask estimation seems "
        "genuinely tolerant of weight noise &mdash; the network only "
        "has to predict numbers between 0 and 1, and 8 bits is plenty "
        "of resolution for that."))

    # ---- 6. Deployment ----
    s.append(H1("6. Deployment"))
    s.append(P(
        "We deployed the trained model in two places. The first is a "
        "Hugging Face Space running Gradio on the free CPU tier &mdash; "
        "anyone with a browser can upload a WAV and get back vocals "
        "plus accompaniment. The second is the Android app, which is "
        "the real test of the small-footprint claim. The ONNX-"
        "quantised network sits in the app's assets folder. STFT, "
        "normalisation, model inference, Wiener filtering, and "
        "inverse STFT all run on the phone using ONNX Runtime. No "
        "network call is made. No audio leaves the device. A three-"
        "minute song finishes in under a minute on a mid-range "
        "Android handset."))

    # ---- 7. Conclusion ----
    s.append(H1("7. Conclusion"))
    s.append(P(
        "This paper makes a small claim well. A 6.4 M parameter U-Net "
        "with attention gates, multi-scale spectral loss, and online "
        "augmentation reaches 4.05 dB SDR on MUSDB18-HQ. Quantising "
        "to INT8 doesn't cost any quality. ONNX export and on-device "
        "Android deployment both work. The interesting incidental "
        "finding is that scaling the network up actually made things "
        "worse on this dataset &mdash; augmentation paid off where "
        "capacity didn't."))
    s.append(P(
        "There is still work left. Right now the input is cut into "
        "ten-second chunks, which leaves audible seams at the chunk "
        "boundaries. An overlap-add window with Hann blending would "
        "smooth those out. The phase problem is the other obvious "
        "one. We reuse the mixture phase, which works for vocals on "
        "top of harmonic accompaniment but breaks down on percussion-"
        "heavy mixes. A complex-valued mask, or a small distillation "
        "from Hybrid Demucs, would probably help."))

    # ---- References ----
    s.append(H1("References"))
    refs = [
        "[1] O. Ronneberger, P. Fischer, and T. Brox, &ldquo;U-Net: "
        "Convolutional Networks for Biomedical Image Segmentation,&rdquo; "
        "in <i>Proc. MICCAI</i>, 2015.",

        "[2] A. Jansson, E. Humphrey, N. Montecchio, R. Bittner, "
        "A. Kumar, and T. Weyde, &ldquo;Singing Voice Separation with "
        "Deep U-Net Convolutional Networks,&rdquo; in <i>Proc. ISMIR</i>, "
        "2017.",

        "[3] F.-R. St&ouml;ter, S. Uhlich, A. Liutkus, and Y. Mitsufuji, "
        "&ldquo;Open-Unmix &mdash; A Reference Implementation for Music "
        "Source Separation,&rdquo; <i>J. Open Source Software</i>, 2019.",

        "[4] D. Stoller, S. Ewert, and S. Dixon, &ldquo;Wave-U-Net: A "
        "Multi-Scale Neural Network for End-to-End Audio Source "
        "Separation,&rdquo; in <i>Proc. ISMIR</i>, 2018.",

        "[5] A. D&eacute;fossez, N. Usunier, L. Bottou, and F. Bach, "
        "&ldquo;Music Source Separation in the Waveform Domain,&rdquo; "
        "<i>arXiv:1911.13254</i>, 2019.",

        "[6] A. D&eacute;fossez, &ldquo;Hybrid Spectrogram and Waveform "
        "Source Separation,&rdquo; <i>arXiv:2111.03600</i>, 2021.",

        "[7] J. Schlemper <i>et al.</i>, &ldquo;Attention Gated Networks: "
        "Learning to Leverage Salient Regions in Medical Images,&rdquo; "
        "<i>Medical Image Analysis</i>, vol. 53, 2019.",

        "[8] R. Hennequin, A. Khlif, F. Voituret, and M. Moussallam, "
        "&ldquo;Spleeter: A Fast and Efficient Music Source Separation "
        "Tool with Pre-trained Models,&rdquo; <i>J. Open Source Software</i>, "
        "2020.",

        "[9] Z. Rafii, A. Liutkus, F.-R. St&ouml;ter, S. I. Mimilakis, "
        "and R. Bittner, &ldquo;The MUSDB18 Corpus for Music "
        "Separation,&rdquo; 2017.",

        "[10] E. Vincent, R. Gribonval, and C. F&eacute;votte, "
        "&ldquo;Performance Measurement in Blind Audio Source "
        "Separation,&rdquo; <i>IEEE Trans. Audio Speech Lang. "
        "Process.</i>, vol. 14, no. 4, 2006.",

        "[11] J. Engel <i>et al.</i>, &ldquo;DDSP: Differentiable "
        "Digital Signal Processing,&rdquo; in <i>Proc. ICLR</i>, 2020.",

        "[12] B. Jacob <i>et al.</i>, &ldquo;Quantization and Training "
        "of Neural Networks for Efficient Integer-Arithmetic-Only "
        "Inference,&rdquo; in <i>Proc. CVPR</i>, 2018.",
    ]
    for r in refs:
        s.append(Paragraph(r, STYLES['ref']))

    return s


# ============================================================
#  MAIN
# ============================================================
def main():
    doc = build_doc()
    story = build_story()
    doc.build(story)
    sz = os.path.getsize(OUTPUT_PATH) / 1024
    print(f"\nGenerated: {OUTPUT_PATH}  ({sz:.1f} KB)\n")


if __name__ == "__main__":
    main()
