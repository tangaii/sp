# DReSP TADPOLE Ablation Figure

This standalone directory contains a plotting script, its data CSV, a 600 DPI PNG, a vector PDF, and an audit JSON. It does not train models or modify model code, checkpoints, historical result files, or the existing ABIDE figures.

## Data and interpretation

Panel (a) is the CAM-only TADPOLE paper reference, ACC 89.12% and AUC_original 90.84%. No SD was supplied, so the CSV leaves both SD fields empty and the plot has no error bars for (a).

Panels (b)–(d) are historical results with training–test overlap. Their values and population SDs are from E83.9.5-G1, E83.9.5-G6, and E83.9.2-G2 respectively. Error bars show the supplied SDs without rescaling. The AUC_original field is the historical hard-prediction one-hot macro OVR metric.

Because (a) is a paper reference and (b)–(d) come from separate historical overlap-contaminated experiments, these four groups are not a strict same-protocol ablation and do not provide uncontaminated generalization evidence. Their visual juxtaposition is descriptive only.

## Figure specification

The figure follows the paper's paired-bar style. ACC uses blue #91BEF5 and AUC_original uses pink #F4A7D2. It has a white background, title TADPOLE, x-axis groups (a)–(d), separate left ACC and right AUC_original axes, and 86–100% limits on both axes. Bar labels show means to two decimal places. SD error bars and caps are drawn only for panels (b)–(d).

The PNG is 2100 × 1500 pixels at 600 DPI. The PDF is a single-page vector export with embedded TrueType fonts.

## Reproduce

Run `python plot_ablation.py` from this directory. The script reads `ablation_data.csv`, regenerates `tadpole_ablation.png` and `tadpole_ablation.pdf`, runs structural and numeric assertions, and writes `audit.json`. Python, NumPy, Matplotlib, and Pillow are required.
