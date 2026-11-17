"""Music genre classifier: a fine-tuned Audio Spectrogram Transformer (AST) served with Gradio.

The model is one half of the ensemble from the IITM Deep Learning "Messy Mashup" Kaggle competition.
This demo runs the AST alone on CPU, so its predictions are not the competition submission.
"""
import inspect
import logging
import os

import gradio as gr
import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

MODEL_DIR = os.getenv("MODEL_DIR", "./ast_model_final")
SAMPLE_RATE = 16000
MAX_FRAMES = 1024            # the feature extractor keeps 1024 frames of 10 ms
WINDOW_SECONDS = MAX_FRAMES / 100
MIN_SECONDS = 3.0
log = logging.getLogger("genre-classifier")
REPO_URL = "https://github.com/kbxai/Messy-Mashup-Genre-Classification"
PORTFOLIO_URL = "https://kbxai.github.io/projects/messy-mashup/"

feature_extractor = ASTFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
model = ASTForAudioClassification.from_pretrained(MODEL_DIR).eval()
LABELS = [model.config.id2label[i] for i in range(len(model.config.id2label))]


def spectrogram_figure(features: np.ndarray, frames: int):
    """Draw the log-mel input the model actually received (time on x, mel bins on y)."""
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=150)
    fig.patch.set_facecolor("#15131d")
    ax.set_facecolor("#15131d")
    ax.imshow(features[:frames].T, origin="lower", aspect="auto", cmap="inferno",
              extent=[0, frames / 100, 0, features.shape[1]])
    ax.set_xlabel("seconds", color="#a8a2b0", fontsize=8)
    ax.set_ylabel("mel bin", color="#a8a2b0", fontsize=8)
    ax.tick_params(colors="#a8a2b0", labelsize=7, length=2)
    for side in ax.spines.values():
        side.set_color("#2a2633")
    fig.tight_layout(pad=0.4)
    return fig


def classify(audio_path):
    if not audio_path:
        raise gr.Error("Add a clip first: upload a file, record one, or pick an example below.")
    try:
        waveform, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    except Exception as exc:  # unreadable or unsupported file
        log.exception("Could not decode %s", audio_path)
        raise gr.Error("Could not read this file. Try a WAV, MP3 or OGG file.") from exc
    seconds = len(waveform) / SAMPLE_RATE
    if seconds < MIN_SECONDS:
        raise gr.Error(f"This clip is {seconds:.1f} s long. Use at least {MIN_SECONDS:.0f} seconds of music.")

    inputs = feature_extractor(waveform, sampling_rate=SAMPLE_RATE, padding="max_length",
                               max_length=MAX_FRAMES, truncation=True, return_tensors="pt")
    with torch.no_grad():
        probabilities = model(inputs["input_values"]).logits.softmax(dim=-1)[0].tolist()

    scores = {label: float(p) for label, p in zip(LABELS, probabilities)}
    frames = min(MAX_FRAMES, int(seconds * 100))
    figure = spectrogram_figure(inputs["input_values"][0].numpy(), frames)
    plt.close(figure)
    used = min(seconds, WINDOW_SECONDS)
    note = (f"The model heard the first {used:.1f} s of your {seconds:.1f} s clip."
            if seconds > WINDOW_SECONDS else f"The model heard the whole {seconds:.1f} s clip.")
    return scores, figure, note


HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500&display=swap" rel="stylesheet">
<meta name="description" content="Upload or record a music clip and a fine-tuned Audio Spectrogram Transformer predicts one of 10 genres.">
"""

CSS = """
.gradio-container { max-width: 1080px !important; margin: 0 auto !important; }
#intro h1 { font-family: 'Newsreader', Georgia, serif; font-weight: 400; font-size: clamp(2rem, 4.5vw, 3rem);
            line-height: 1.08; letter-spacing: -0.01em; margin: 0.25em 0 0.3em; color: #efe9df; }
#intro p { max-width: 62ch; color: #a8a2b0; font-size: 1.02rem; line-height: 1.6; margin: 0; }
#heard { color: #a8a2b0; font-size: 0.9rem; }
#examples-note p, #credits p { color: #a8a2b0; font-size: 0.86rem; line-height: 1.55; max-width: 70ch; }
#credits a, #examples-note a, #intro a { color: #f6a347; }
#credits { border-top: 1px solid #2a2633; margin-top: 1.5rem; padding-top: 1rem; }
.build-table table { font-size: 0.9rem; }
"""

INK, SURFACE, LINE, PAPER, MUTED, AMBER = "#0b0a12", "#15131d", "#2a2633", "#efe9df", "#a8a2b0", "#f6a347"
_colors = dict(
    body_background_fill=INK, background_fill_primary=SURFACE, background_fill_secondary=INK,
    block_background_fill=SURFACE, block_border_color=LINE, border_color_primary=LINE,
    body_text_color=PAPER, body_text_color_subdued=MUTED, block_label_text_color=MUTED,
    block_title_text_color=PAPER, input_background_fill=INK,
    button_primary_background_fill=AMBER, button_primary_background_fill_hover="#ffb866",
    button_primary_text_color=INK, button_secondary_background_fill=SURFACE,
    button_secondary_text_color=PAPER, color_accent=AMBER, color_accent_soft="#3a2a17",
    link_text_color=AMBER, table_even_background_fill=SURFACE, table_odd_background_fill=INK,
)
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.orange,
    neutral_hue=gr.themes.colors.stone,
    font=[gr.themes.GoogleFont("Geist"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
)
# Same colours in light and dark mode, so the page always looks the same.
_settable = set(inspect.signature(THEME.set).parameters)
THEME.set(**_colors, **{f"{k}_dark": v for k, v in _colors.items() if f"{k}_dark" in _settable})

with gr.Blocks(title="Music genre classifier") as demo:
    gr.Markdown(
        "# Music genre classifier\n"
        "A fine-tuned Audio Spectrogram Transformer listens to a clip and predicts one of 10 genres: "
        "blues, classical, country, disco, hip-hop, jazz, metal, pop, reggae and rock. "
        "Upload a file, record from your microphone, or try an example.",
        elem_id="intro",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Music clip")
            run = gr.Button("Classify clip", variant="primary")
            gr.Examples(
                examples=[["examples/strauss-waltz.ogg"], ["examples/milenberg-joys.ogg"],
                          ["examples/turkey-in-the-straw.ogg"]],
                example_labels=["Strauss waltz", "Milenberg Joys (1923)", "Turkey in the Straw"],
                inputs=audio, label="Examples",
            )
            gr.Markdown(
                "The examples are 12-second excerpts of recordings by the United States Air Force Band, "
                "which are in the public domain. *Turkey in the Straw* is a country fiddle tune, but this "
                "concert-band arrangement comes out as classical: the model hears instruments and texture, "
                "not where a song comes from.",
                elem_id="examples-note",
            )
        with gr.Column(scale=6):
            label = gr.Label(num_top_classes=5, label="Predicted genre")
            heard = gr.Markdown(elem_id="heard")
            spectrogram = gr.Plot(label="What the model saw: the log-mel spectrogram of your clip")

    with gr.Accordion("How this model was built", open=False):
        gr.Markdown(
            "Built for a private IITM Deep Learning Kaggle competition. The test set was noisy 30-second "
            "mashups, so the training set was 10,000 synthetic noisy clips made from 1,000 clean stems with "
            "ESC-50 background noise, validated with 5-fold StratifiedGroupKFold grouped by song.\n\n"
            "| Model | Macro F1 |\n|---|---|\n"
            "| MFCC + Random Forest / Gradient Boosting (validation) | about 0.45 to 0.49 |\n"
            "| ResNet-50 on log-mel spectrograms (validation) | about 0.92 |\n"
            "| Audio Spectrogram Transformer, this model (validation) | about 0.96 |\n"
            "| 60/40 AST + ResNet-50 ensemble with test-time augmentation (final leaderboard) | 0.954 |\n\n"
            "This page runs the AST alone on a CPU, without the ResNet-50 half or test-time augmentation, "
            "so it is not the system that scored 0.954. Its confidence scores are often close to 100% even "
            "when it is wrong, because the model was never calibrated.",
            elem_classes="build-table",
        )

    gr.Markdown(
        f"Built by [Kartik Bajaj]({PORTFOLIO_URL}). Training code and notebooks on [GitHub]({REPO_URL}).",
        elem_id="credits",
    )

    run.click(classify, inputs=audio, outputs=[label, spectrogram, heard], api_name="classify")

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, head=HEAD, footer_links=["api"])
