"""
Render an architecture figure for every model in the paper.

Model code is executed directly out of notebooks/bpnet-linear.ipynb rather than
duplicated here, so the figures cannot drift from the notebook. Each model is written
as PDF (vector, for \\includegraphics) and PNG (for previewing).
"""
import json
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402
import keras  # noqa: E402
from keras import layers, ops  # noqa: E402

ROOT = os.environ.get(
    "BPNET_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NOTEBOOK = os.path.join(ROOT, "notebooks", "bpnet-linear.ipynb")
FIGURE_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIGURE_DIR, exist_ok=True)

# Constants the architecture cells rely on. TAB_DIM is fixed by the feature table.
NAMESPACE = dict(
    keras=keras, layers=layers, ops=ops, np=np,
    TAB_DIM=145, N_PARTS=18, EMBED_DIM=64, DROPOUT=0.5, SEQUENCE_LENGTH=20,
    BODY_PARTS=[
        "Abdomen/Core", "Achilles", "Ankle", "Arm/Elbow", "Back", "Calf", "Foot",
        "Groin/Adductor", "Hamstring", "Hand/Wrist", "Head/Face/Neck", "Heel", "Hip",
        "Knee", "Leg/Shin", "Quadriceps", "Shoulder", "Other",
    ],
    NEURAL_CONFIG=dict(epochs=12, learning_rate=1e-3, dropout=0.5, patience=3,
                       schedule="constant"),
    METIC_CONFIG=dict(epochs=30, learning_rate=3e-4, dropout=0.2, patience=6,
                      schedule="warmup_cosine"),
)
NAMESPACE["PART_INDEX"] = {n: i for i, n in enumerate(NAMESPACE["BODY_PARTS"])}

WANTED = ("class PeriodicLinearEmbedding", "class PerPartLoRA", "class AnatomicalGAT",
          "ANATOMICAL_EDGES", "def build_bpnet", "def build_metic_style",
          "def build_flat_mlp", "def build_bpnet_plr_anat")

notebook = json.load(open(NOTEBOOK, encoding="utf-8"))
loaded = 0
for cell in notebook["cells"]:
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"])
    if not any(marker in source for marker in WANTED):
        continue
    body = "\n".join(l for l in source.split("\n")
                     if not l.strip().startswith("!") and not l.strip().startswith("build_bpnet("))
    try:
        exec(compile(body, "<notebook>", "exec"), NAMESPACE)
        loaded += 1
    except Exception as exc:
        print(f"  skipped a cell: {type(exc).__name__}: {exc}")

print(f"loaded {loaded} architecture cells from the notebook\n")
build_bpnet = NAMESPACE["build_bpnet"]

FIGURES = [
    ("fig_bpnet_linear", "BPNet-Linear (proposed)", lambda: build_bpnet("linear")),
    ("fig_bpnet_mlp", "BPNet-MLP", lambda: build_bpnet("mlp")),
    ("fig_bpnet_plr", "BPNet-PLR", lambda: build_bpnet("plr")),
    ("fig_bpnet_gat", "BPNet-GAT", lambda: build_bpnet("mlp", adapter="graph")),
    ("fig_flat_mlp", "Flat-MLP", NAMESPACE["build_flat_mlp"]),
    ("fig_metic_style", "METIC-style", NAMESPACE["build_metic_style"]),
    ("fig_bpnet_plr_anat", "BPNet-PLR-anat", lambda: NAMESPACE["build_bpnet_plr_anat"](False)),
    ("fig_bpnet_plr_both", "BPNet-PLR-both", lambda: NAMESPACE["build_bpnet_plr_anat"](True)),
    ("fig_bpnet_lora", "BPNet-LoRA", lambda: build_bpnet("mlp", adapter="lora")),
    # Figure 1 in the paper: drawn at the MLP instantiation so every stage is visible.
    ("fig1_keras_plotmodel", "BPNet (Figure 1)", lambda: build_bpnet("mlp", name="BPNet")),
]

print(f"{'figure':<26} {'model':<24} {'params':>10}")
print("-" * 64)
for stem, label, factory in FIGURES:
    model = factory()
    for extension in ("pdf", "png"):
        keras.utils.plot_model(
            model,
            to_file=os.path.join(FIGURE_DIR, f"{stem}.{extension}"),
            show_shapes=True,
            show_layer_names=True,
            show_layer_activations=True,
            dpi=200,
            rankdir="TB",
        )
    print(f"{stem:<26} {label:<24} {model.count_params():>10,}")
    del model
    keras.backend.clear_session()

print(f"\nwrote {2 * len(FIGURES)} files to {FIGURE_DIR}")
