"""
Online behavior — signal-detection decomposition
=================================================

The ``behavior_sdt`` annotation reads the online 2-AFC direction judgments
per *source* clip through equal-variance signal-detection theory. The
forward render's hit rate ``F`` and the reversed render's correct-rejection
rate ``B`` split into sensitivity ``d'`` — the part of the percept that
flips sign under reversal — and criterion ``c`` — the part that does not
(negative = bias toward "forward"). The condensed table has one row per
source; each render's YAML carries the same ``source`` block next to that
render's own numbers and a corpus-level context.
"""

# %%
# The per-video YAML: this render's numbers + the shared pair decomposition.

from AOTaccess.stimulus_info_access import StimuliInfoAccess

stim = StimuliInfoAccess()
fw = stim.read_video_behavior_sdt(1, "fw")
rv = stim.read_video_behavior_sdt(1, "rv")
print("render fw:", fw["render"])
print("render rv:", rv["render"])
print("source block identical in both files:", fw["source"] == rv["source"])
src = fw["source"]
print(f"d' = {src['dprime']:.2f}, c = {src['c']:.2f}, "
      f"accuracy = {src['accuracy']:.2f}, forward rate = {src['forward_rate']:.2f}")

# %%
# The conventions travel with every file, so a single YAML reads on its own.

for key, text in fw["conventions"].items():
    print(f"{key:>20}: {text}")

# %%
# The condensed table — one row per source, in the annotations manifest
# folder. The producer stages it until that folder is writable, and the
# reader raises ``DataNotFoundError`` in the meantime — so the rest of this
# example is guarded.

from AOTaccess.errors import DataNotFoundError

try:
    df = stim.read_behavior_sdt_table()
except DataNotFoundError as err:
    print("condensed table not merged yet:", err)
    df = None
else:
    print(df.shape, "sources × columns")
    cols = ["source_id", "dprime", "c", "accuracy", "forward_rate", "inspection_set"]
    print(df[cols].head(5).to_string(index=False))

# %%
# Sensitivity vs criterion. The YAML's ``corpus_context`` carries the bias
# plateau — the mean criterion over the window of d' where c is
# interpretable — and the d' bound beyond which it no longer is.

import matplotlib.pyplot as plt

if df is not None:
    ctx = fw["corpus_context"]
    plateau = ctx["bias_plateau"]
    lo, hi = plateau["window_dprime"]

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter(df.dprime, df.c, s=4, alpha=0.3)
    ax.axvspan(lo, hi, color="0.92", zorder=0, label="bias-plateau window")
    ax.axhline(plateau["mean_c"], color="k", linewidth=0.8,
               label=f"plateau mean c = {plateau['mean_c']:.2f}")
    ax.axvline(ctx["c_interpretable_below_dprime"], color="k",
               linestyle="--", linewidth=0.5, label="c interpretable below")
    ax.axhline(0, color="k", linewidth=0.3)
    ax.set_xlabel("sensitivity d′ (probit units)")
    ax.set_ylabel("criterion c (negative = forward bias)")
    ax.set_title(f"Per-source SDT decomposition (N = {len(df)})")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()

# %%
# The (F, B) pair behind each decomposition. Sources on the anti-diagonal
# have d' = 0 (the two renders are told apart no better than chance); the
# diagonal is c = 0 (no direction bias).

if df is not None:
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(df.F_raw, df.B_raw, s=4, alpha=0.3)
    ax.plot([0, 1], [1, 0], "k--", linewidth=0.5, label="d′ = 0")
    ax.plot([0, 1], [0, 1], "k:", linewidth=0.5, label="c = 0")
    ax.set_xlabel('F — P("forward" | forward render)')
    ax.set_ylabel('B — P("backward" | reversed render)')
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    fig.tight_layout()

# %%
# Flagged sources: ``inspection_set`` is ``"none"`` for the bulk of the
# corpus and names a diagnostic set otherwise.

if df is not None:
    print(df.inspection_set.value_counts().to_string())
    flagged = df[df.inspection_set != "none"].sort_values("dprime").head(5)
    cols = ["source_id", "dprime", "c", "F_raw", "B_raw", "inspection_set"]
    print(flagged[cols].to_string(index=False))
