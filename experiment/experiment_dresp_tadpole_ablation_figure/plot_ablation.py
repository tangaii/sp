#!/usr/bin/env python3
"""Render and audit the TADPOLE ablation comparison from the adjacent CSV."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "ablation_data.csv"
PNG_PATH = ROOT / "tadpole_ablation.png"
PDF_PATH = ROOT / "tadpole_ablation.pdf"
AUDIT_PATH = ROOT / "audit.json"
README_PATH = ROOT / "README.md"
EXPECTED_GROUPS = ["(a)", "(b)", "(c)", "(d)"]
ACC_COLOR = "#91BEF5"
AUC_COLOR = "#F4A7D2"
Y_MIN = 86.0
Y_MAX = 100.0
Y_TICKS = np.arange(86.0, 100.1, 2.0)
PNG_DPI = 600
FIGSIZE_INCHES = (3.5, 2.5)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_data() -> list[dict[str, Any]]:
    with DATA_PATH.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))

    if [row["group"] for row in rows] != EXPECTED_GROUPS:
        raise ValueError(f"Expected groups in order {EXPECTED_GROUPS}")

    expected_identities = [
        "MICCAI 2025 paper",
        "E83.9.5-G1",
        "E83.9.5-G6",
        "E83.9.2-G2",
    ]
    if [row["experiment_identity"] for row in rows] != expected_identities:
        raise ValueError("Experiment identities do not match the requested four groups")

    for row in rows:
        for field in ("acc_mean_pct", "auc_original_mean_pct"):
            row[field] = float(row[field])
        for field in ("acc_sd_pct", "auc_original_sd_pct"):
            row[field] = None if row[field].strip() == "" else float(row[field])

    if rows[0]["acc_sd_pct"] is not None or rows[0]["auc_original_sd_pct"] is not None:
        raise ValueError("Panel (a) SDs must remain unknown")
    if any(row["provenance"] != "TRAIN_TEST_OVERLAP_CONTAMINATED" for row in rows[1:]):
        raise ValueError("Panels (b)–(d) must retain the overlap-contamination provenance")
    if any(row[field] is None for row in rows[1:] for field in ("acc_sd_pct", "auc_original_sd_pct")):
        raise ValueError("Panels (b)–(d) require verified SD values")

    return rows


def metric_values(rows: list[dict[str, Any]], field: str) -> np.ndarray:
    return np.asarray([row[field] for row in rows], dtype=float)


def finite_sd_values(rows: list[dict[str, Any]], field: str) -> np.ndarray:
    return np.asarray([np.nan if row[field] is None else row[field] for row in rows], dtype=float)


def draw_errorbars(
    axis: plt.Axes,
    positions: np.ndarray,
    means: np.ndarray,
    sds: np.ndarray,
    error_style: dict[str, Any],
) -> int:
    available = np.isfinite(sds)
    if available.any():
        axis.errorbar(positions[available], means[available], yerr=sds[available], **error_style)
    return int(available.sum())


def annotate_values(
    axis: plt.Axes,
    positions: np.ndarray,
    means: np.ndarray,
    sds: np.ndarray,
    x_offset_points: float,
) -> None:
    for x_value, mean, sd in zip(positions, means, sds):
        has_sd = np.isfinite(sd)
        anchor_y = mean + sd if has_sd else mean
        offset_points = 2.0 if has_sd else 2.8
        axis.annotate(
            f"{mean:.2f}",
            xy=(x_value, anchor_y),
            xytext=(x_offset_points, offset_points),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=5.7,
            color="#24282C",
            clip_on=False,
        )


def main() -> None:
    rows = read_data()
    ROOT.mkdir(parents=True, exist_ok=True)

    centers = np.arange(len(rows), dtype=float)
    bar_width = 0.30
    acc_positions = centers - bar_width / 2.0
    auc_positions = centers + bar_width / 2.0
    acc_means = metric_values(rows, "acc_mean_pct")
    acc_sds = finite_sd_values(rows, "acc_sd_pct")
    auc_means = metric_values(rows, "auc_original_mean_pct")
    auc_sds = finite_sd_values(rows, "auc_original_sd_pct")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "axes.labelsize": 7.2,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 7.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.65,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    figure, axis_acc = plt.subplots(figsize=FIGSIZE_INCHES)
    axis_auc = axis_acc.twinx()
    axis_auc.patch.set_visible(False)

    edge_color = "#34383D"
    bar_style = {"edgecolor": edge_color, "linewidth": 0.40, "zorder": 2}
    acc_bars = axis_acc.bar(
        acc_positions,
        acc_means - Y_MIN,
        bottom=Y_MIN,
        width=bar_width,
        color=ACC_COLOR,
        **bar_style,
    )
    auc_bars = axis_auc.bar(
        auc_positions,
        auc_means - Y_MIN,
        bottom=Y_MIN,
        width=bar_width,
        color=AUC_COLOR,
        **bar_style,
    )

    error_style = {
        "fmt": "none",
        "ecolor": edge_color,
        "elinewidth": 0.7,
        "capsize": 2.0,
        "capthick": 0.7,
        "zorder": 4,
    }
    acc_error_count = draw_errorbars(axis_acc, acc_positions, acc_means, acc_sds, error_style)
    auc_error_count = draw_errorbars(axis_auc, auc_positions, auc_means, auc_sds, error_style)
    annotate_values(axis_acc, acc_positions, acc_means, acc_sds, x_offset_points=-2.2)
    annotate_values(axis_auc, auc_positions, auc_means, auc_sds, x_offset_points=2.2)

    for axis in (axis_acc, axis_auc):
        axis.set_ylim(Y_MIN, Y_MAX)
        axis.set_yticks(Y_TICKS)
        axis.spines["top"].set_visible(False)
        axis.grid(False)
    axis_acc.spines["right"].set_visible(False)
    axis_auc.spines["left"].set_visible(False)
    axis_auc.spines["bottom"].set_visible(False)

    axis_acc.set_xlim(-0.56, len(rows) - 0.44)
    axis_acc.set_xticks(centers, [row["group"] for row in rows])
    axis_acc.set_ylabel("ACC (%)", labelpad=3)
    axis_auc.set_ylabel("AUC_original (%)", labelpad=3)
    axis_acc.tick_params(axis="both", length=2.1, width=0.55, color=edge_color, pad=2.0)
    axis_auc.tick_params(axis="y", length=2.1, width=0.55, color=edge_color, pad=2.0)

    figure.text(0.5, 0.965, "TADPOLE", ha="center", va="top", fontsize=9.5)
    legend_handles = [
        Patch(facecolor=ACC_COLOR, edgecolor=edge_color, linewidth=0.45, label="ACC"),
        Patch(facecolor=AUC_COLOR, edgecolor=edge_color, linewidth=0.45, label="AUC_original"),
    ]
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=2,
        frameon=False,
        handlelength=1.0,
        handleheight=0.75,
        handletextpad=0.4,
        columnspacing=1.2,
        borderaxespad=0.0,
    )
    figure.subplots_adjust(left=0.16, right=0.84, bottom=0.29, top=0.78)
    figure.text(
        0.5,
        0.17,
        "(a) Paper reference. (b)–(d) Historical results with train–test overlap.",
        ha="center",
        va="center",
        fontsize=5.2,
        color="#34383D",
    )
    figure.text(
        0.5,
        0.095,
        "Not a strict same-protocol ablation or uncontaminated generalization evidence.",
        ha="center",
        va="center",
        fontsize=5.2,
        color="#34383D",
    )

    figure.savefig(PNG_PATH, dpi=PNG_DPI, facecolor="white")
    figure.savefig(PDF_PATH, facecolor="white")

    if len(acc_bars) != 4 or len(auc_bars) != 4:
        raise AssertionError("Expected eight bars, with two bars in each panel")
    if acc_error_count != 3 or auc_error_count != 3:
        raise AssertionError("Expected exactly six error bars, excluding panel (a)")
    if len(axis_acc.texts) != 4 or len(axis_auc.texts) != 4:
        raise AssertionError("Expected one two-decimal mean annotation per bar")
    expected_annotations = [f"{value:.2f}" for value in acc_means] + [f"{value:.2f}" for value in auc_means]
    observed_annotations = [text.get_text() for text in (*axis_acc.texts, *axis_auc.texts)]
    if observed_annotations != expected_annotations:
        raise AssertionError("Bar labels must show each mean rounded to exactly two decimals")
    if axis_acc.get_ylim() != (Y_MIN, Y_MAX) or axis_auc.get_ylim() != (Y_MIN, Y_MAX):
        raise AssertionError("Both y-axes must span 86–100 percent")

    with Image.open(PNG_PATH) as image:
        png_width, png_height = image.size
        png_dpi = image.info.get("dpi", (0.0, 0.0))
        png_mode = image.mode
        corner_pixels = [image.convert("RGB").getpixel(point) for point in ((0, 0), (png_width - 1, 0), (0, png_height - 1), (png_width - 1, png_height - 1))]
    if (png_width, png_height) != (2100, 1500):
        raise AssertionError(f"Unexpected PNG pixel dimensions {(png_width, png_height)}")
    if any(abs(float(value) - PNG_DPI) > 0.5 for value in png_dpi):
        raise AssertionError(f"PNG DPI metadata is not 600: {png_dpi}")
    if any(pixel != (255, 255, 255) for pixel in corner_pixels):
        raise AssertionError("PNG corners do not confirm the white background")

    color_samples = []
    expected_colors = {"ACC": (145, 190, 245), "AUC_original": (244, 167, 210)}
    sample_axis_specs = [
        ("ACC", axis_acc, acc_positions),
        ("AUC_original", axis_auc, auc_positions),
    ]
    pixel_scale = PNG_DPI / figure.dpi
    with Image.open(PNG_PATH) as image:
        rgb_image = image.convert("RGB")
        for metric, axis, positions in sample_axis_specs:
            for group, position in zip(EXPECTED_GROUPS, positions):
                display_x, display_y = axis.transData.transform((position, Y_MIN + 1.0))
                pixel = (
                    round(display_x * pixel_scale),
                    image.height - 1 - round(display_y * pixel_scale),
                )
                color = rgb_image.getpixel(pixel)
                if color != expected_colors[metric]:
                    raise AssertionError(f"Unexpected fill color for {group} {metric}: {color}")
                color_samples.append({"group": group, "metric": metric, "rgb": list(color)})

    pdf_bytes = PDF_PATH.read_bytes()
    if not pdf_bytes.startswith(b"%PDF-"):
        raise AssertionError("PDF signature is missing")
    if b"/Subtype /Image" in pdf_bytes:
        raise AssertionError("PDF contains a raster image XObject")
    if b"/FontFile2" not in pdf_bytes:
        raise AssertionError("PDF does not contain an embedded TrueType font")
    media_boxes = re.findall(rb"/MediaBox\s*\[\s*([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*\]", pdf_bytes)
    if not any(
        math.isclose(float(box[2]) - float(box[0]), 252.0, abs_tol=0.1)
        and math.isclose(float(box[3]) - float(box[1]), 180.0, abs_tol=0.1)
        for box in media_boxes
    ):
        raise AssertionError(f"PDF page size does not match 3.5 × 2.5 inches: {media_boxes}")

    source_summaries = {}
    for row in rows[1:]:
        source_path = Path(row["source"])
        if not source_path.is_file():
            raise FileNotFoundError(f"Historical summary source is unavailable: {source_path}")
        source_summaries[row["experiment_identity"]] = {
            "file": str(source_path),
            "sha256": sha256(source_path),
        }

    expected_values = [
        (89.12, None, 90.84, None),
        (94.3220, 1.5103, 95.6839, 2.0018),
        (94.8192, 1.3762, 96.1496, 1.7106),
        (95.3107, 1.9673, 96.3511, 1.9301),
    ]
    observed_values = [
        (row["acc_mean_pct"], row["acc_sd_pct"], row["auc_original_mean_pct"], row["auc_original_sd_pct"])
        for row in rows
    ]
    if observed_values != expected_values:
        raise AssertionError("CSV values do not exactly match the requested input values")

    audit = {
        "status": "PASS_STRUCTURAL_AND_NUMERIC_CHECKS",
        "experiment": "DReSP TADPOLE Ablation Figure",
        "generated_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "inputs": {
            "csv": {"file": DATA_PATH.name, "sha256": sha256(DATA_PATH)},
            "script": {"file": Path(__file__).name, "sha256": sha256(Path(__file__))},
            "historical_source_summaries": source_summaries,
            "groups": [
                {
                    "group": row["group"],
                    "model_name": row["model_name"],
                    "identity": row["experiment_identity"],
                    "provenance": row["provenance"],
                    "acc_mean_pct": row["acc_mean_pct"],
                    "acc_sd_pct": row["acc_sd_pct"],
                    "auc_original_mean_pct": row["auc_original_mean_pct"],
                    "auc_original_sd_pct": row["auc_original_sd_pct"],
                    "errorbars_drawn": row["acc_sd_pct"] is not None and row["auc_original_sd_pct"] is not None,
                }
                for row in rows
            ],
        },
        "figure": {
            "title": "TADPOLE",
            "x_axis_groups": EXPECTED_GROUPS,
            "colors": {"ACC": ACC_COLOR, "AUC_original": AUC_COLOR},
            "y_axes_pct": {"ACC_left": [Y_MIN, Y_MAX], "AUC_original_right": [Y_MIN, Y_MAX]},
            "tick_values_pct": Y_TICKS.tolist(),
            "bar_count": len(acc_bars) + len(auc_bars),
            "errorbar_count": acc_error_count + auc_error_count,
            "errorbar_endpoints_pct": {
                row["group"]: {
                    "ACC": None if row["acc_sd_pct"] is None else [row["acc_mean_pct"] - row["acc_sd_pct"], row["acc_mean_pct"] + row["acc_sd_pct"]],
                    "AUC_original": None if row["auc_original_sd_pct"] is None else [row["auc_original_mean_pct"] - row["auc_original_sd_pct"], row["auc_original_mean_pct"] + row["auc_original_sd_pct"]],
                }
                for row in rows
            },
            "annotation_text": [text.get_text() for text in (*axis_acc.texts, *axis_auc.texts)],
            "font_family": "DejaVu Sans",
            "font_sizes_pt": {"mean_labels": 5.7, "axes": 7.2, "title": 9.5, "legend": 7.0},
            "disclosure": [
                "(a) Paper reference. (b)–(d) Historical results with train–test overlap.",
                "Not a strict same-protocol ablation or uncontaminated generalization evidence.",
            ],
        },
        "artifacts": {
            "png": {
                "file": PNG_PATH.name,
                "sha256": sha256(PNG_PATH),
                "width_px": png_width,
                "height_px": png_height,
                "dpi_metadata": [float(value) for value in png_dpi],
                "mode": png_mode,
                "corner_pixels_rgb": corner_pixels,
                "interior_color_samples_rgb": color_samples,
            },
            "readme": {"file": README_PATH.name, "sha256": sha256(README_PATH)},
            "pdf": {
                "file": PDF_PATH.name,
                "sha256": sha256(PDF_PATH),
                "signature": pdf_bytes[:8].decode("ascii", errors="replace"),
                "page_size_points": [252.0, 180.0],
                "contains_raster_image_xobject": b"/Subtype /Image" in pdf_bytes,
                "embedded_truetype_font": b"/FontFile2" in pdf_bytes,
                "font_subtype_type0": b"/Subtype /Type0" in pdf_bytes,
                "font_base_names": sorted(name.decode("latin1") for name in re.findall(rb"/BaseFont\s*/([^\s/]+)", pdf_bytes)),
                "font_type_rcparam": matplotlib.rcParams["pdf.fonttype"],
            },
        },
        "checks": {
            "four_group_order_and_identity": "PASS",
            "all_means_and_known_sds_match_requested_values": "PASS",
            "historical_source_summary_files_hashed": "PASS",
            "panel_a_sd_missing_and_errorbars_omitted": "PASS",
            "eight_two_decimal_labels_match_means": "PASS",
            "six_errorbars_match_known_sd_values": "PASS",
            "eight_mean_labels_rounded_to_two_decimals": "PASS",
            "acc_blue_and_auc_original_pink_hex": "PASS",
            "rendered_bar_pixels_match_exact_hex_colors": "PASS",
            "dual_y_axes_both_86_to_100_percent": "PASS",
            "strict_provenance_disclosure_present": "PASS",
            "png_2100x1500_600dpi_white_background": "PASS",
            "pdf_vector_without_raster_image_and_with_embedded_truetype": "PASS",
        },
        "visual_review": {"status": "PENDING_MANUAL_OPEN"},
    }
    AUDIT_PATH.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plt.close(figure)


if __name__ == "__main__":
    main()
