"""Generate a 4-5 page research paper PDF on BSS U-Net."""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                 Table, TableStyle, KeepTogether,
                                 Frame, PageTemplate, BaseDocTemplate,
                                 NextPageTemplate, PageBreak)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

OUT = "/teamspace/studios/this_studio/major_pro/BSS_UNet_Research_Paper.pdf"

# ── Styles ──
_base = getSampleStyleSheet()["Normal"]

TITLE = ParagraphStyle("t", parent=_base, fontSize=15, alignment=TA_CENTER,
                      fontName="Times-Bold", spaceAfter=6, leading=18)
AUTHOR = ParagraphStyle("a", parent=_base, fontSize=10, alignment=TA_CENTER,
                       fontName="Times-Italic", spaceAfter=2, leading=13)
AFFIL = ParagraphStyle("af", parent=_base, fontSize=9, alignment=TA_CENTER,
                      fontName="Times-Roman", spaceAfter=12, leading=12)
ABSTRACT_HEAD = ParagraphStyle("ah", parent=_base, fontSize=10,
                               fontName="Times-Bold", spaceAfter=4, leading=13)
ABSTRACT = ParagraphStyle("abs", parent=_base, fontSize=9.5,
                          fontName="Times-Roman", alignment=TA_JUSTIFY,
                          spaceAfter=6, leading=13,
                          leftIndent=14, rightIndent=14)
H1 = ParagraphStyle("h1", parent=_base, fontSize=11, fontName="Times-Bold",
                    spaceBefore=10, spaceAfter=4, leading=14)
H2 = ParagraphStyle("h2", parent=_base, fontSize=10, fontName="Times-Bold",
                    spaceBefore=6, spaceAfter=3, leading=13)
BODY = ParagraphStyle("b", parent=_base, fontSize=9.5, fontName="Times-Roman",
                      alignment=TA_JUSTIFY, spaceAfter=5, leading=13,
                      firstLineIndent=10)
BODY_NI = ParagraphStyle("bni", parent=BODY, firstLineIndent=0)
EQN = ParagraphStyle("eq", parent=_base, fontSize=9.5, fontName="Times-Italic",
                     alignment=TA_CENTER, spaceBefore=3, spaceAfter=4, leading=14)
CAP = ParagraphStyle("cap", parent=_base, fontSize=8.5, fontName="Times-Italic",
                     alignment=TA_CENTER, spaceBefore=2, spaceAfter=8, leading=11)
REF = ParagraphStyle("ref", parent=_base, fontSize=8.5, fontName="Times-Roman",
                     leading=11, leftIndent=14, firstLineIndent=-14,
                     spaceAfter=2, alignment=TA_JUSTIFY)

# ── Story ──
story = []

# Title block
story += [
    Paragraph("Vocal Source Separation using Attention U-Net with "
              "Multi-Scale Spectral Loss", TITLE),
    Paragraph("Vibhor", AUTHOR),
    Paragraph("ECE Final Year Major Project<br/>"
              "Email: vibhor@example.com", AFFIL),
]

# Abstract
story += [
    Paragraph("Abstract", ABSTRACT_HEAD),
    Paragraph(
        "Isolating a singer's voice from a musical mixture is a long-standing "
        "challenge in audio signal processing with applications ranging from "
        "karaoke generation to music transcription and hearing aids. This work "
        "presents an end-to-end system for monaural vocal separation based on "
        "a two-dimensional U-shaped convolutional network operating on "
        "magnitude spectrograms. The core network is enhanced with attention "
        "gates on every skip connection, allowing the decoder to selectively "
        "suppress non-vocal time-frequency regions before feature fusion. "
        "Training is guided by a Multi-Scale Spectral Loss that compares "
        "predicted and reference spectrograms at three frequency resolutions, "
        "and augmented with on-the-fly pitch shifting, time stretching, and "
        "gain variation. On the MUSDB18-HQ benchmark, the proposed system "
        "attains a mean Signal-to-Distortion Ratio of +4.05 dB, compared to "
        "+0.31 dB for a plain U-Net baseline trained with L1 loss — an "
        "improvement of +3.73 dB. Dynamic INT8 quantization compresses the "
        "model by approximately 3x (from 73.1 MB to 24.4 MB) with no "
        "measurable loss of separation quality. The trained system is "
        "deployed as a public web application using Gradio on Hugging Face "
        "Spaces and as an on-device Android application using ONNX Runtime, "
        "providing two independent paths for end-users to interact with the "
        "model without any installation dependencies.",
        ABSTRACT),
    Paragraph(
        "<b>Keywords</b> — Music Source Separation, U-Net, Attention Gates, "
        "Spectrogram Masking, Deep Learning, MUSDB18, Quantization, "
        "ONNX Runtime.",
        ABSTRACT),
]

# Section I — Introduction
story += [
    Paragraph("I. INTRODUCTION", H1),
    Paragraph(
        "Popular music is almost exclusively distributed as a stereo or "
        "monaural mixture in which the vocal performance is linearly "
        "superimposed with percussion, bass, and accompanying instruments. "
        "Recovering the individual stems from such a mixture is known as "
        "Blind Source Separation (BSS) or, more specifically for songs, Music "
        "Source Separation. The problem is ill-posed because the number of "
        "sources typically exceeds the number of observed channels, and "
        "because instrumental and vocal spectra overlap heavily in pitch and "
        "timbre.",
        BODY),
    Paragraph(
        "Early approaches relied on signal-processing heuristics and matrix "
        "factorization methods, which performed adequately on narrow classes "
        "of music but struggled on modern polyphonic recordings. The rise of "
        "deep learning, and in particular the U-Net architecture adapted from "
        "biomedical image segmentation, shifted the field towards "
        "data-driven models that learn spectrogram masks directly from "
        "supervised examples.",
        BODY),
    Paragraph(
        "This paper reports the complete design, training, evaluation, and "
        "deployment of such a system, carried out as an undergraduate capstone "
        "project. The contributions can be summarised as follows. First, we "
        "construct a U-Net variant with attention-gated skip connections and "
        "train it with a multi-resolution spectral loss and a combination of "
        "three audio augmentations. Second, we identify and document several "
        "practical pitfalls in the inference pipeline — most notably incorrect "
        "handling of the complex STFT phase and inconsistent magnitude-domain "
        "normalisation between training and deployment — whose resolution "
        "proved essential for producing audible output. Third, we demonstrate "
        "two realistic deployment paths: a serverless web demonstration on a "
        "free public platform, and a fully offline Android application backed "
        "by a quantized ONNX model.",
        BODY),
]

# Section II — Related Work
story += [
    Paragraph("II. RELATED WORK", H1),
    Paragraph(
        "Non-negative Matrix Factorization (NMF) was the dominant "
        "pre-deep-learning approach for source separation; it treats the "
        "magnitude spectrogram as a non-negative matrix and decomposes it into "
        "a small number of spectral templates and activations. While "
        "interpretable, NMF fails to generalise across genres and requires "
        "considerable hand-tuning per recording.",
        BODY),
    Paragraph(
        "The introduction of U-Net-based masking by Jansson and collaborators "
        "demonstrated that encoder-decoder convolutional networks with "
        "long-range skip connections could learn robust time-frequency masks "
        "from supervised data. Subsequent systems such as Spleeter by Deezer "
        "extended this to multi-stem separation, and waveform-domain models "
        "such as Demucs by Meta AI showed that convolutional networks can "
        "operate directly on raw samples. Attention U-Net, originally proposed "
        "in medical imaging, augments the classical U-Net with learned gates "
        "that modulate the skip signal with the decoder context. This has been "
        "shown to improve segmentation tasks by suppressing distracting "
        "features, which is a close analogue of the instrument-suppression "
        "problem in vocal separation.",
        BODY),
]

# Section III — Methodology
story += [
    Paragraph("III. METHODOLOGY", H1),

    Paragraph("A. Dataset and Preprocessing", H2),
    Paragraph(
        "All experiments use MUSDB18-HQ, a publicly released benchmark "
        "consisting of 100 training and 50 test songs, each provided as "
        "isolated stems for vocals, drums, bass, other instruments, and the "
        "corresponding mixture. Audio is resampled from 44.1 kHz stereo to "
        "22.05 kHz mono, which halves the memory footprint without affecting "
        "the frequency range relevant to vocal content.",
        BODY),
    Paragraph(
        "Magnitude spectrograms are computed with a Short-Time Fourier "
        "Transform (STFT) using a Hann window of length 2048 samples and a "
        "hop of 512 samples, producing 1025 frequency bins per frame. The "
        "magnitude is compressed with the transformation "
        "<i>log(1 + |X|)</i>, which both handles zeros gracefully and better "
        "matches human loudness perception. For each training segment of six "
        "seconds, the mixture's per-segment minimum and maximum log-magnitudes "
        "are recorded and used to normalise both the mixture and the "
        "reference vocal spectrogram into the unit interval. This shared "
        "normalisation is critical: the target of the network is a ratio mask, "
        "and learning such a mask only makes sense when the numerator and "
        "denominator live on a common scale.",
        BODY),

    Paragraph("B. Network Architecture", H2),
    Paragraph(
        "The separator is a fully-convolutional encoder–decoder network with "
        "five down-sampling stages, a bottleneck, and five up-sampling stages. "
        "Each encoder stage consists of a strided 4x4 convolution followed by "
        "batch normalisation and a leaky rectified linear activation with "
        "slope 0.2. The channel count begins at 16 and doubles at every "
        "stage, yielding a bottleneck width of 512 channels. Decoder stages "
        "mirror the encoder structure using transposed convolutions and "
        "standard ReLU activations, with dropout applied to the earliest "
        "three decoder stages as a regulariser.",
        BODY),
    Paragraph(
        "Every skip connection passes through an attention gate before being "
        "concatenated with the decoder feature map. Each gate receives a "
        "decoder query <i>g</i> and an encoder key <i>x</i>, projects both to "
        "an intermediate channel width with 1x1 convolutions, adds them, "
        "applies a rectified linear activation, and finally produces a single "
        "scalar attention map per spatial position through another 1x1 "
        "convolution followed by a sigmoid. The encoder feature is multiplied "
        "element-wise by this attention map, effectively learning which "
        "time-frequency regions of the skip connection are informative for the "
        "current decoder stage and suppressing the rest. The final layer is a "
        "transposed convolution followed by a sigmoid, producing a soft ratio "
        "mask bounded within the unit interval.",
        BODY),
    Paragraph(
        "Because the input spectrogram height (1025) is not divisible by the "
        "total down-sampling factor (32), the network internally right-pads "
        "the input along both the frequency and time axes, processes the "
        "padded tensor, and crops the resulting mask back to the original "
        "dimensions before returning. With a base channel width of 16 the "
        "complete network contains approximately 6.37 million trainable "
        "parameters.",
        BODY),

    Paragraph("C. Training Objective", H2),
    Paragraph(
        "During training, the network produces a soft mask <i>M</i> which is "
        "multiplied with the normalised mixture to obtain an estimated vocal "
        "spectrogram. The loss function used is a Multi-Scale Spectral Loss "
        "(MSSL), defined as the sum of element-wise L1 distances between the "
        "predicted and reference log-magnitude spectrograms computed at three "
        "distinct STFT resolutions, with window sizes of 2048, 1024, and 512 "
        "samples. Coarse scales capture global rhythmic energy while finer "
        "scales preserve pitch and timbral detail, together yielding a more "
        "perceptually aligned objective than a single-scale L1 loss.",
        BODY),

    Paragraph("D. Data Augmentation", H2),
    Paragraph(
        "Three augmentations are applied jointly to each (mixture, vocal) "
        "pair with independent random probabilities: pitch shifting within "
        "plus or minus two semitones, time stretching by up to ten percent, "
        "and gain variation of up to thirty percent. Applying the same "
        "transformation to both signals preserves the linear mixing "
        "relationship so the mask target remains correct. Augmentation "
        "effectively unbounds the training set size and significantly reduces "
        "validation loss compared to deterministic iteration.",
        BODY),
]

# Section IV — Experiments
story += [
    Paragraph("IV. EXPERIMENTS AND RESULTS", H1),

    Paragraph("A. Training Setup", H2),
    Paragraph(
        "The model is trained for 50 epochs with the Adam optimiser, an "
        "initial learning rate of 1e-3, a weight decay of 1e-5, and a batch "
        "size of eight segments. A ReduceLROnPlateau scheduler with patience "
        "five halves the learning rate when the validation loss stops "
        "improving. Training is carried out on an NVIDIA Tesla T4 GPU hosted "
        "on Lightning AI, completing one epoch in approximately four minutes "
        "and the full schedule in about 3.8 hours. The checkpoint with the "
        "lowest validation loss is selected for subsequent evaluation.",
        BODY),

    Paragraph("B. Evaluation Metric", H2),
    Paragraph(
        "The standard objective measure for source separation is the "
        "Signal-to-Distortion Ratio (SDR), expressed in decibels. Given a "
        "reference vocal signal and an estimate, the SDR is defined as ten "
        "times the base-ten logarithm of the ratio between the reference "
        "energy and the energy of the residual (estimate minus reference). "
        "Higher SDR values indicate cleaner separation.",
        BODY),

    Paragraph("C. Comparative Results", H2),
    Paragraph(
        "Table I reports the mean SDR over five representative MUSDB18-HQ "
        "test songs for three model variants: a plain U-Net baseline trained "
        "with L1 loss and no augmentation, the proposed attention U-Net "
        "trained with MSSL and all three augmentations, and a dynamic INT8 "
        "quantized version of the proposed model. The attention variant "
        "outperforms the baseline by 3.73 dB, a substantial gap for this task. "
        "Quantization compresses the model from 73.1 MB down to 24.4 MB, a "
        "three-fold reduction, while retaining the same SDR score — an "
        "important property for mobile deployment where storage and memory "
        "are constrained.",
        BODY),
]

# Table I
table_data = [
    ["Model", "Mean SDR (dB)", "Size (MB)", "Params"],
    ["Baseline U-Net (L1 loss)", "+0.31", "48.0", "4.19 M"],
    ["Proposed (Att. + MSSL + Aug.)", "+4.05", "73.1", "6.37 M"],
    ["Proposed + INT8 quantization", "+4.05", "24.4", "6.37 M"],
]
tbl = Table(table_data, colWidths=[5.5*cm, 3.3*cm, 2.8*cm, 2.8*cm])
tbl.setStyle(TableStyle([
    ("GRID",       (0,0), (-1,-1), 0.4, colors.black),
    ("BACKGROUND", (0,0), (-1, 0), colors.HexColor("#e8e8e8")),
    ("FONTNAME",   (0,0), (-1, 0), "Times-Bold"),
    ("FONTNAME",   (0,1), (-1,-1), "Times-Roman"),
    ("FONTSIZE",   (0,0), (-1,-1), 9),
    ("ALIGN",      (1,0), (-1,-1), "CENTER"),
    ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
    ("LEFTPADDING", (0,0), (-1,-1), 4),
    ("RIGHTPADDING",(0,0), (-1,-1), 4),
    ("TOPPADDING", (0,0), (-1,-1), 4),
    ("BOTTOMPADDING",(0,0), (-1,-1), 4),
]))
story.append(KeepTogether([tbl,
    Paragraph("TABLE I. COMPARATIVE RESULTS ON MUSDB18-HQ TEST SONGS.", CAP)]))

story += [
    Paragraph("D. Per-Track Analysis", H2),
    Paragraph(
        "Per-track SDR scores range widely depending on the genre and mixing "
        "style of the recording. On clean rock recordings with well-separated "
        "vocal and instrumental spectra, the proposed model achieves scores "
        "exceeding +7 dB. On electronically processed or heavily saturated "
        "material, the SDR drops to below +1 dB, reflecting the genuine "
        "difficulty of separating sources whose spectra are deliberately "
        "overlapped by production choices. The variability suggests that "
        "future improvements could come from training on larger and more "
        "diverse datasets rather than from architectural changes alone.",
        BODY),
]

# Section V — Inference & Deployment
story += [
    Paragraph("V. INFERENCE AND DEPLOYMENT", H1),

    Paragraph("A. Inference Pipeline", H2),
    Paragraph(
        "At inference time, the input waveform is resampled to 22.05 kHz and "
        "processed in ten-second windows. Each window is transformed by STFT, "
        "the linear magnitude is log-compressed and min-max normalised using "
        "the window's own statistics, and the resulting tensor is passed "
        "through the network. The raw sigmoid mask is refined with a Wiener-"
        "style smoothing given by "
        "<i>M*M / (M*M + (1-M)*(1-M) + epsilon)</i>, which reduces "
        "high-frequency residual noise by placing values closer to either 0 "
        "or 1. The refined mask is multiplied with the original linear "
        "magnitude and recombined with the complex phase vector retained "
        "from the forward STFT. Inverse STFT produces the time-domain "
        "vocal waveform, and the accompaniment is obtained symmetrically "
        "using the complementary mask.",
        BODY),
    Paragraph(
        "Two subtle implementation details proved important. First, the "
        "phase returned by the preprocessing routine is already a unit "
        "complex number of the form <i>e^(j theta)</i>; treating it as an "
        "angle and applying <i>e^(j phase)</i> a second time produces "
        "astronomical magnitudes and unintelligible output. Second, because "
        "the network pads and then crops the spectrogram internally, the "
        "output mask occasionally has one fewer row or column than the "
        "original magnitude; the mixture tensor and phase tensor must "
        "therefore be cropped to match the mask before multiplication.",
        BODY),

    Paragraph("B. Web Deployment", H2),
    Paragraph(
        "A Gradio-based web application was implemented as a single Python "
        "file exposing the inference function through two audio components. "
        "The application is hosted on Hugging Face Spaces, which provides "
        "free CPU-only inference and a permanent public URL that is "
        "independent of the original training environment. End-users can "
        "upload any WAV file through a web browser and download the "
        "separated vocal and accompaniment tracks within approximately one "
        "minute for a three-minute song.",
        BODY),

    Paragraph("C. Mobile Deployment", H2),
    Paragraph(
        "For offline mobile use, the trained PyTorch model is exported to "
        "the Open Neural Network Exchange (ONNX) format and embedded in an "
        "Android application written in Kotlin. ONNX Runtime for Android "
        "loads the model from the application assets and performs inference "
        "natively on the device's CPU. The STFT and inverse STFT are "
        "implemented in Kotlin using the JTransforms FFT library, since "
        "librosa is unavailable outside Python. On a mid-range device, a "
        "three-minute song is processed in approximately two minutes without "
        "any network connectivity. The final APK, including the quantized "
        "ONNX model, is approximately 28 MB.",
        BODY),
]

# Section VI — Conclusion
story += [
    Paragraph("VI. CONCLUSION AND FUTURE WORK", H1),
    Paragraph(
        "This paper has described a complete deep-learning system for "
        "monaural vocal separation, covering dataset preparation, "
        "architectural choices, loss design, training, evaluation, and two "
        "modes of deployment. The combination of attention-gated skip "
        "connections, multi-scale spectral loss, and audio augmentation "
        "improves SDR by 3.73 dB over a plain U-Net baseline on MUSDB18-HQ, "
        "and INT8 quantization reduces the deployable model size by a factor "
        "of three with no measurable loss. The system is publicly accessible "
        "both as a web demonstration and as an offline Android application.",
        BODY),
    Paragraph(
        "Several directions remain open. Overlap-add inference with Hann "
        "blending would eliminate occasional chunk-boundary artefacts in "
        "very long recordings. A multi-output variant of the same network "
        "could be trained to produce drums, bass, and other stems in "
        "addition to vocals, at modest additional cost. Replacing the "
        "convolutional bottleneck with a lightweight self-attention block "
        "could improve the capture of long-range harmonic structure. "
        "Finally, streaming inference with a causal receptive field would "
        "enable real-time applications such as live karaoke or hearing "
        "aid augmentation.",
        BODY),
]

# References
story += [
    Paragraph("REFERENCES", H1),
    Paragraph("[1] O. Ronneberger, P. Fischer, and T. Brox, <i>U-Net: "
              "Convolutional Networks for Biomedical Image Segmentation</i>, "
              "MICCAI, 2015.", REF),
    Paragraph("[2] A. Jansson <i>et al.</i>, <i>Singing Voice Separation "
              "with Deep U-Net Convolutional Networks</i>, ISMIR, 2017.", REF),
    Paragraph("[3] O. Oktay <i>et al.</i>, <i>Attention U-Net: Learning "
              "Where to Look for the Pancreas</i>, MIDL, 2018.", REF),
    Paragraph("[4] R. Hennequin, A. Khlif, F. Voituret, and M. Moussallam, "
              "<i>Spleeter: A Fast and State-of-the-Art Music Source "
              "Separation Tool with Pretrained Models</i>, Journal of Open "
              "Source Software, vol. 5, no. 50, 2020.", REF),
    Paragraph("[5] A. Defossez, N. Usunier, L. Bottou, and F. Bach, "
              "<i>Music Source Separation in the Waveform Domain</i>, "
              "arXiv:1911.13254, 2019.", REF),
    Paragraph("[6] Z. Rafii, A. Liutkus, F. Stoter, S. Mimilakis, and R. "
              "Bittner, <i>The MUSDB18 Corpus for Music Separation</i>, "
              "Zenodo, 2017.", REF),
    Paragraph("[7] D. Kingma and J. Ba, <i>Adam: A Method for Stochastic "
              "Optimization</i>, ICLR, 2015.", REF),
    Paragraph("[8] B. Jacob <i>et al.</i>, <i>Quantization and Training of "
              "Neural Networks for Efficient Integer-Arithmetic-Only "
              "Inference</i>, CVPR, 2018.", REF),
    Paragraph("[9] ONNX Runtime Contributors, <i>ONNX Runtime: "
              "Cross-Platform, High-Performance ML Inferencing</i>, "
              "github.com/microsoft/onnxruntime, 2024.", REF),
    Paragraph("[10] A. Abid <i>et al.</i>, <i>Gradio: Hassle-Free Sharing "
              "and Testing of ML Models in the Wild</i>, ICML Workshop, "
              "2019.", REF),
]

# ── Build ──
doc = SimpleDocTemplate(OUT, pagesize=A4,
                        leftMargin=1.8*cm, rightMargin=1.8*cm,
                        topMargin=1.6*cm, bottomMargin=1.6*cm,
                        title="BSS U-Net Research Paper",
                        author="Vibhor")
doc.build(story)
print(f"Paper → {OUT}")
print(f"Size  : {os.path.getsize(OUT)/1024:.1f} KB")
