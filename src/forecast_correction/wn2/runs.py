"""The runs of the WN2 head study (#17), in one place: the report (``head_report.py``), the dashboard entries
(``dashboard_entries.py``) and the page read their keys, paths, labels and head/control pairs from here, so adding an
arm is one edit.

Paths are under ``MODELS_DIR`` (``/data/models`` on the training Volume).
"""

from dataclasses import dataclass

# the core candidates of #12 (the selection there is not redone); "transformer" is the winner's run, trained to the same
# cutoff as every run here (2023-11-22), so it is the baseline the heads are compared with
CORE = {"raw": "raw/v1", "rolling_bias": "rolling_bias/v1", "xgboost": "xgboost/v2", "lstm": "lstm/v2",
        "transformer": "transformer/v1"}
BASE = "transformer"


@dataclass(frozen=True)
class Run:
    path: str
    label: str


WN2 = {
    "wn2_ctrl_s0": Run("wn2_transformer/ctrl_s0", "Transformer, retrained (control, seed 0)"),
    "wn2_ctrl_s1": Run("wn2_transformer/ctrl_s1", "Transformer, retrained (control, seed 1)"),
    "wn2_head_s0": Run("wn2_transformer/head_s0", "Retrained with all 512 latents (seed 0)"),
    "wn2_head_s1": Run("wn2_transformer/head_s1", "Retrained with all 512 latents (seed 1)"),
    "wn2_pca16_s0": Run("wn2_transformer/pca16_s0", "Retrained with 16 principal components (seed 0)"),
    "wn2_pca16_s1": Run("wn2_transformer/pca16_s1", "Retrained with 16 principal components (seed 1)"),
    "wn2_fhead_ctrl_s0": Run("wn2_transformer/fhead_ctrl_s0", "Head on the frozen Transformer, no latents (control, seed 0)"),
    "wn2_fhead_ctrl_s1": Run("wn2_transformer/fhead_ctrl_s1", "Head on the frozen Transformer, no latents (control, seed 1)"),
    "wn2_fhead_pca16_s0": Run("wn2_transformer/fhead_pca16_s0", "Head on the frozen Transformer, 16 principal components (seed 0)"),
    "wn2_fhead_pca16_s1": Run("wn2_transformer/fhead_pca16_s1", "Head on the frozen Transformer, 16 principal components (seed 1)"),
}


@dataclass(frozen=True)
class Arm:
    """One way of feeding the latents, with its control: same code, data, splits and seeds, only the latents differ."""

    key: str
    label: str
    heads: tuple[str, ...]  # run keys, one per seed
    controls: tuple[str, ...]  # the matching controls, same seeds


ARMS = (
    Arm("pca16", "Retrained, 16 principal components", ("wn2_pca16_s0", "wn2_pca16_s1"), ("wn2_ctrl_s0", "wn2_ctrl_s1")),
    Arm("all_512", "Retrained, all 512 latents", ("wn2_head_s0", "wn2_head_s1"), ("wn2_ctrl_s0", "wn2_ctrl_s1")),
    Arm("frozen_pca16", "Head on the frozen Transformer, 16 principal components", ("wn2_fhead_pca16_s0", "wn2_fhead_pca16_s1"),
        ("wn2_fhead_ctrl_s0", "wn2_fhead_ctrl_s1")),
)
HEADS = tuple(k for arm in ARMS for k in arm.heads)  # the runs with latents

PATHS = {**CORE, **{k: r.path for k, r in WN2.items()}}
LABELS = {BASE: "Transformer, #12 winner (same cutoff)", **{k: r.label for k, r in WN2.items()}}
