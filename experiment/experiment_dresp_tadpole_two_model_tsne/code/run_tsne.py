#!/usr/bin/env python3
"""Run the locked two-model TADPOLE t-SNE, metrics, scans and figures."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import argparse
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.manifold._t_sne import _joint_probabilities
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


EXP = Path(__file__).resolve().parents[1]
FEATURE_DIR = EXP / "inputs/features"
COORD_DIR = EXP / "results/coordinates"
FORMAL_DIR = EXP / "results/figures/formal"
PAIRED_DIR = EXP / "results/figures/paired"
SCAN_DIR = EXP / "results/figures/scan"
MODEL_IDS = ("SPromptGL", "DReSP")
CLASS_NAMES = ("NC", "MCI", "AD")
COLORS = {0: "#4C9A91", 1: "#E6B15C", 2: "#D98282"}
FORMAL_A = {"P0": (1.0, 0.0), "P1": (0.85, 0.0), "P2": (0.65, 0.0),
            "P3": (0.45, 0.0), "P4": (1.0, 0.5), "P5": (1.0, 1.0),
            "P6": (0.85, 0.5), "P7": (0.65, 0.5), "P8": (0.45, 1.0), "P9": (0.25, 2.0)}
FORMAL_B = {"S0": (1.0, 0.0), "S1": (0.9, 0.0), "S2": (0.75, 0.0),
            "S3": (1.0, 0.25), "S4": (0.9, 0.25), "S5": (0.75, 0.25),
            "S6": (0.75, 0.5), "S7": (0.6, 0.5), "S8": (0.4, 1.0), "S9": (1.0, 1.0)}
SCAN_A = [(a, b) for a in (1.0, 0.85, 0.65, 0.45, 0.25) for b in (0.0, 0.25, 0.5, 1.0, 2.0)]
SCAN_B = [(s, g) for s in (1.0, 0.9, 0.75, 0.6, 0.4) for g in (0.0, 0.1, 0.25, 0.5, 1.0)]
METRICS = [
    "silhouette_raw240", "silhouette_standardized240", "silhouette_pca50", "silhouette_2d",
    "nc_within_distance", "mci_within_distance", "ad_within_distance", "macro_within_distance",
    "weighted_within_distance", "normalized_within_distance", "nc_mci_distance", "nc_ad_distance",
    "mci_ad_distance", "macro_between_distance", "between_within_ratio", "trustworthiness_15",
    "trustworthiness_30", "neighborhood_overlap_15", "neighborhood_overlap_30", "tsne_kl_divergence",
    "original_space_kl_divergence"
]


def sha_bytes(data: bytes):
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path):
    return sha_bytes(path.read_bytes())


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_contexts():
    contexts = {}
    patient_ids = labels_reference = None
    for model in MODEL_IDS:
        for fold in range(1, 11):
            path = FEATURE_DIR / f"{model}_fold{fold:02d}.npz"
            with np.load(path, allow_pickle=False) as z:
                labels = z["labels"].astype(np.int64)
                ids = z["patient_ids"].astype(str)
                native = z["native_cam"].astype(np.float64)
                enhanced = z["enhanced_cam"].astype(np.float64)
                train_idx = z["train_idx"].astype(np.int64)
                test_idx = z["test_idx"].astype(np.int64)
                if native.shape != (598, 240) or enhanced.shape != (598, 240):
                    raise RuntimeError(f"invalid feature shape {path}")
                if not np.isfinite(native).all() or not np.isfinite(enhanced).all():
                    raise RuntimeError(f"non-finite features {path}")
                if model == "SPromptGL" and not np.allclose(native, enhanced, rtol=0, atol=0):
                    raise RuntimeError(f"SPromptGL enhanced feature differs from native {path}")
                features = native if model == "SPromptGL" else enhanced
                feature_sha = sha_file(path)
                cache_dir = FEATURE_DIR / "preprocessed"
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path = cache_dir / f"{model}_fold{fold:02d}.npz"
                cached = False
                if cache_path.is_file():
                    try:
                        with np.load(cache_path, allow_pickle=False) as cache:
                            cached = (str(cache["feature_sha256"]) == feature_sha
                                      and cache["scaled"].shape == (598, 240)
                                      and cache["pca50"].shape == (598, 50)
                                      and np.isfinite(cache["pca50"]).all())
                            if cached:
                                scaled = cache["scaled"].astype(np.float64)
                                pca50 = cache["pca50"].astype(np.float64)
                    except Exception:
                        cached = False
                if not cached:
                    scaler = StandardScaler()
                    scaled = scaler.fit_transform(features)
                    reducer = PCA(n_components=50, random_state=0)
                    pca50 = reducer.fit_transform(scaled)
                    with cache_path.open("wb") as handle:
                        np.savez_compressed(handle, feature_sha256=np.asarray(feature_sha),
                                            scaled=scaled.astype(np.float32), pca50=pca50.astype(np.float32),
                                            scaler_mean=scaler.mean_.astype(np.float64),
                                            scaler_scale=scaler.scale_.astype(np.float64),
                                            pca_components=reducer.components_.astype(np.float64),
                                            pca_explained_variance=reducer.explained_variance_.astype(np.float64))
                if patient_ids is None:
                    patient_ids, labels_reference = ids.copy(), labels.copy()
                elif not np.array_equal(ids, patient_ids) or not np.array_equal(labels, labels_reference):
                    raise RuntimeError(f"patient order or labels differ at {path}")
                contexts[(model, fold)] = {
                    "model": model, "fold": fold, "path": path,
                    "input_sha256": feature_sha, "ids": ids, "labels": labels,
                    "features": features, "scaled": scaled, "pca50": pca50,
                    "train_idx": train_idx, "test_idx": test_idx,
                }
    if np.bincount(labels_reference, minlength=3).tolist() != [209, 315, 74]:
        raise RuntimeError("class counts changed")
    return contexts, patient_ids, labels_reference


def knn(points, k):
    return NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(points).kneighbors(points, return_distance=False)[:, 1:]


def high_dimensional_probabilities(pca50):
    sq = cdist(pca50, pca50, metric="sqeuclidean")
    return _joint_probabilities(sq, desired_perplexity=100, verbose=0)


def original_kl(coords, p):
    q = 1.0 / (1.0 + pdist(coords, metric="sqeuclidean"))
    q = q / np.maximum(q.sum(), 1e-30)
    p = np.asarray(p, dtype=np.float64)
    p = p / np.maximum(p.sum(), 1e-30)
    return float(np.sum(p * np.log(np.maximum(p, 1e-12) / np.maximum(q, 1e-12))))


def preprocess_contexts(contexts):
    for context in contexts.values():
        context["pca_neighbors_15"] = knn(context["pca50"], 15)
        context["pca_neighbors_30"] = knn(context["pca50"], 30)
        context["high_dimensional_probabilities"] = high_dimensional_probabilities(context["pca50"])
        context["base"] = {
            "silhouette_raw240": float(silhouette_score(context["features"], context["labels"])),
            "silhouette_standardized240": float(silhouette_score(context["scaled"], context["labels"])),
            "silhouette_pca50": float(silhouette_score(context["pca50"], context["labels"])),
        }


def fit_c5(pca50):
    started = time.monotonic()
    model = TSNE(n_components=2, perplexity=100, early_exaggeration=48,
                 learning_rate=200, metric="euclidean", init="pca", random_state=0,
                 n_iter=3000, verbose=0)
    coords = model.fit_transform(pca50).astype(np.float32)
    return coords, float(model.kl_divergence_), time.monotonic() - started


def fit_c5_task(task):
    key, pca50 = task
    return key, fit_c5(pca50)


def fit_method_b(pca50, used_labels, s, gamma):
    distances = cdist(pca50, pca50, metric="euclidean")
    upper = distances[np.triu_indices_from(distances, k=1)]
    scale = float(np.median(upper[upper > 0]))
    same = used_labels[:, None] == used_labels[None, :]
    adjusted = np.where(same, s * distances, distances + gamma * scale)
    adjusted = ((adjusted + adjusted.T) / 2.0).astype(np.float64)
    np.fill_diagonal(adjusted, 0.0)
    if not np.isfinite(adjusted).all() or np.any(adjusted < 0) or not np.allclose(adjusted, adjusted.T, atol=1e-12, rtol=0):
        raise RuntimeError("invalid Method B distance matrix")
    started = time.monotonic()
    model = TSNE(n_components=2, perplexity=100, early_exaggeration=48,
                 learning_rate=200, metric="precomputed", init="random", random_state=0,
                 n_iter=3000, verbose=0)
    coords = model.fit_transform(adjusted).astype(np.float32)
    distance_sha = sha_bytes(np.ascontiguousarray(adjusted, dtype=np.float64).tobytes())
    return coords, float(model.kl_divergence_), time.monotonic() - started, scale, distance_sha


def fit_b_task(task):
    key, pca50, used_labels, s, gamma = task
    return key, fit_method_b(pca50, used_labels, s, gamma)


def method_a(coords, labels, alpha, beta):
    coords = np.asarray(coords, dtype=np.float64)
    if alpha == 1.0 and beta == 0.0:
        return np.asarray(coords, dtype=np.float32).copy()
    result = np.empty_like(coords)
    global_center = coords.mean(axis=0)
    for class_id in range(3):
        mask = labels == class_id
        center = coords[mask].mean(axis=0)
        result[mask] = center + alpha * (coords[mask] - center) + beta * (center - global_center)
    return result.astype(np.float32)


def geometry(coords, context, tsne_kl=None):
    labels = context["labels"]
    coords = np.asarray(coords, dtype=np.float64)
    classes = [coords[labels == c] for c in range(3)]
    within = [float(pdist(points).mean()) for points in classes]
    counts = np.asarray([len(points) for points in classes], dtype=float)
    weighted_within = float(np.average(within, weights=counts))
    macro_within = float(np.mean(within))
    all_distances = pdist(coords)
    median_positive = float(np.median(all_distances[all_distances > 0]))
    centers = [points.mean(axis=0) for points in classes]
    between = {}
    for left, right, name in ((0, 1, "nc_mci_distance"), (0, 2, "nc_ad_distance"), (1, 2, "mci_ad_distance")):
        between[name] = float(np.linalg.norm(centers[left] - centers[right]))
    macro_between = float(np.mean(list(between.values())))
    neighbors = knn(coords, 15)
    neighbors30 = knn(coords, 30)
    overlap15 = float(np.mean([len(set(a).intersection(b)) / 15 for a, b in zip(neighbors, context["pca_neighbors_15"])]))
    overlap30 = float(np.mean([len(set(a).intersection(b)) / 30 for a, b in zip(neighbors30, context["pca_neighbors_30"])]))
    metrics = {
        **context["base"],
        "silhouette_2d": float(silhouette_score(coords, labels)),
        "nc_within_distance": within[0], "mci_within_distance": within[1], "ad_within_distance": within[2],
        "macro_within_distance": macro_within, "weighted_within_distance": weighted_within,
        "normalized_within_distance": macro_within / median_positive if median_positive else math.inf,
        **between, "macro_between_distance": macro_between,
        "between_within_ratio": macro_between / macro_within if macro_within else math.inf,
        "trustworthiness_15": float(trustworthiness(context["pca50"], coords, n_neighbors=15, metric="euclidean")),
        "trustworthiness_30": float(trustworthiness(context["pca50"], coords, n_neighbors=30, metric="euclidean")),
        "neighborhood_overlap_15": overlap15, "neighborhood_overlap_30": overlap30,
        "tsne_kl_divergence": "" if tsne_kl is None else float(tsne_kl),
        "original_space_kl_divergence": original_kl(coords, context["high_dimensional_probabilities"]),
        "n_patients": 598, "nc_count": 209, "mci_count": 315, "ad_count": 74,
    }
    return metrics


def save_coord(name, coords):
    path = COORD_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(coords, dtype=np.float32))
    return path, sha_file(path)


def row(context, method, group, coords, labels_source, params, tsne_kl=None, d_scale=None,
        coord_path=None, metric_cache=None):
    coordinate_sha = sha_bytes(np.ascontiguousarray(coords, dtype=np.float32).tobytes())
    metric_key = (context["model"], context["fold"], coordinate_sha)
    if metric_cache is not None and metric_key in metric_cache:
        values = dict(metric_cache[metric_key])
    else:
        values = geometry(coords, context)
        if metric_cache is not None:
            metric_cache[metric_key] = dict(values)
    values["tsne_kl_divergence"] = "" if tsne_kl is None else float(tsne_kl)
    result = {"model": context["model"], "fold": context["fold"], "method": method, "group": group,
              "labels_used": labels_source, "supervision_type": (
                  "UNSUPERVISED_C5" if method == "C5" or labels_source.startswith("none") else
                  "SHUFFLED_LABEL_CONTROL_EXPLORATORY" if labels_source.startswith("shuffled") else
                  "LABEL_GUIDED_EXPLORATORY" if method == "A" else "SUPERVISED_LABEL_AWARE_TSNE_EXPLORATORY"),
              "input_sha256": context["input_sha256"], "coordinate_path": str(coord_path) if coord_path else "",
              "coordinate_sha256": sha_file(coord_path) if coord_path else "", "d_scale": "" if d_scale is None else d_scale}
    result.update({"alpha": "", "beta": "", "s": "", "gamma": ""})
    result.update(params)
    result.update(values)
    return result


def limits(points, pad=0.08):
    stacked = np.vstack(points)
    lo, hi = stacked.min(axis=0), stacked.max(axis=0)
    span = np.maximum(hi - lo, 1.0)
    return [(float(lo[i] - pad * span[i]), float(hi[i] + pad * span[i])) for i in range(2)]


def scatter_axis(axis, points, labels, title=None, xlim=None, ylim=None):
    for class_id, name in enumerate(CLASS_NAMES):
        mask = labels == class_id
        axis.scatter(points[mask, 0], points[mask, 1], s=9, alpha=0.72,
                     c=COLORS[class_id], edgecolors="none", label=name)
    if title:
        axis.set_title(title, fontsize=11)
    if xlim and ylim:
        axis.set_xlim(*xlim); axis.set_ylim(*ylim)
    axis.set_xticks([]); axis.set_yticks([]); axis.set_facecolor("white")


def make_formal_figure(coords, labels, title, path, dpi=600):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), facecolor="white")
    for i, model in enumerate(MODEL_IDS):
        xlim, ylim = limits([coords[model]])
        scatter_axis(axes[i], coords[model], labels, f"({chr(97 + i)}) {model}\nn=598", xlim, ylim)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, title="True label")
    display_title = textwrap.fill(title, width=88, break_long_words=False)
    fig.suptitle(display_title, fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", metadata={"Title": title}, pil_kwargs={"compress_level": 1})
    plt.close(fig)


def make_scan_figure(coords, labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), facecolor="white")
    for i, model in enumerate(MODEL_IDS):
        xlim, ylim = limits([coords[model]])
        scatter_axis(axes[i], coords[model], labels, f"({chr(97 + i)}) {model}\nn=598", xlim, ylim)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, title="True label")
    display_title = textwrap.fill(title, width=74, break_long_words=False)
    fig.suptitle(display_title, fontsize=11, y=0.99)
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    fig.savefig(path, dpi=300, facecolor="white", metadata={"Title": title}, pil_kwargs={"compress_level": 1})
    plt.close(fig)


def make_pair_figure(c5, target, labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), facecolor="white")
    for col, model in enumerate(MODEL_IDS):
        xlim, ylim = limits([c5[model], target[model]])
        scatter_axis(axes[0, col], c5[model], labels, f"({chr(97 + col)}) {model} | C5\nn=598", xlim, ylim)
        scatter_axis(axes[1, col], target[model], labels, "target", xlim, ylim)
        axes[0, col].set_ylabel("C5", fontsize=10)
        axes[1, col].set_ylabel("target", fontsize=10)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, title="True label")
    display_title = textwrap.fill(title, width=68, break_long_words=False)
    fig.suptitle(display_title, fontsize=10.5, y=0.99)
    fig.tight_layout(rect=(0, 0.08, 1, 0.91))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, facecolor="white", metadata={"Title": title}, pil_kwargs={"compress_level": 1})
    plt.close(fig)


def repair_label_titles():
    """Refresh only identity and shuffled-control titles without refitting coordinates."""
    with np.load(FEATURE_DIR / "SPromptGL_fold01.npz", allow_pickle=False) as archive:
        labels = archive["labels"].astype(np.int64)
    formal_path = EXP / "results/formal_metrics.csv"
    scan_path = EXP / "results/scan_metrics.csv"
    formal = pd.read_csv(formal_path)
    scan = pd.read_csv(scan_path)

    for fold in range(1, 11):
        coords = {model: np.load(COORD_DIR / f"A_{model}_P0_fold{fold:02d}.npy", allow_pickle=False)
                  for model in MODEL_IDS}
        title = f"Method A P0 | identity to unsupervised C5 | no labels used | Fold {fold:02d}"
        make_formal_figure(coords, labels, title, FORMAL_DIR / f"A_P0_fold{fold:02d}.png")

        c5 = {model: np.load(COORD_DIR / f"C5_{model}_fold{fold:02d}.npy", allow_pickle=False)
              for model in MODEL_IDS}
        for method, group, label in (("A", "N1", "POST-HOC LABEL-GUIDED / EXPLORATORY"),
                                     ("B", "N2", "SUPERVISED LABEL-AWARE TSNE / EXPLORATORY")):
            target = {}
            for model in MODEL_IDS:
                row_match = formal[(formal["model"] == model) & (formal["fold"] == fold)
                                   & (formal["method"] == method) & (formal["group"] == group)]
                target[model] = np.load(row_match.iloc[0]["coordinate_path"], allow_pickle=False)
            title = (f"C5 vs {method}/{group} | Fold {fold:02d} | {label} | "
                     "shuffled-label negative control | colors and metrics use true labels")
            make_pair_figure(c5, target, labels, title, PAIRED_DIR / f"{method}_{group}_fold{fold:02d}.png")


def render_cached_figures():
    """Render plots from saved coordinates without fitting t-SNE or recomputing metrics."""
    with np.load(FEATURE_DIR / "SPromptGL_fold01.npz", allow_pickle=False) as archive:
        labels = archive["labels"].astype(np.int64)
    formal = pd.read_csv(EXP / "results/formal_metrics.csv")
    scan = pd.read_csv(EXP / "results/scan_metrics.csv")
    formal_index = {
        (row.model, row.method, row.group, int(row.fold)): row.coordinate_path
        for row in formal.itertuples(index=False)
    }

    formal_groups = (
        [("C5", "C5")] + [("A", name) for name in FORMAL_A] + [("A", "N1")]
        + [("B", name) for name in FORMAL_B] + [("B", "N2")]
    )
    for method, group in formal_groups:
        for fold in range(1, 11):
            coords = {
                model: np.load(formal_index[(model, method, group, fold)], allow_pickle=False)
                for model in MODEL_IDS
            }
            if method == "C5":
                title = f"C5 | UNSUPERVISED | Fold {fold:02d}"
            elif method == "A" and group == "P0":
                title = f"Method A P0 | identity to unsupervised C5 | no labels used | Fold {fold:02d}"
            elif method == "A":
                title = f"Method A {group} | POST-HOC LABEL-GUIDED / EXPLORATORY | Fold {fold:02d}"
            elif group == "S0":
                title = f"Method B S0 | unmodified distances / random-init reference | Fold {fold:02d}"
            else:
                title = f"Method B {group} | SUPERVISED LABEL-AWARE TSNE / EXPLORATORY | Fold {fold:02d}"
            if group in ("N1", "N2"):
                title += " | SHUFFLED-LABEL NEGATIVE CONTROL"
            make_formal_figure(coords, labels, title, FORMAL_DIR / f"{method}_{group}_fold{fold:02d}.png")

    paired_groups = [("A", name) for name in FORMAL_A] + [("A", "N1")]
    paired_groups += [("B", name) for name in FORMAL_B] + [("B", "N2")]
    for method, group in paired_groups:
        label_status = (
            "POST-HOC LABEL-GUIDED / EXPLORATORY" if method == "A" and group != "P0" else
            "SUPERVISED LABEL-AWARE TSNE / EXPLORATORY" if method == "B" and group != "S0" else
            "UNSUPERVISED IDENTITY / REFERENCE"
        )
        for fold in range(1, 11):
            c5 = {
                model: np.load(COORD_DIR / f"C5_{model}_fold{fold:02d}.npy", allow_pickle=False)
                for model in MODEL_IDS
            }
            target = {
                model: np.load(formal_index[(model, method, group, fold)], allow_pickle=False)
                for model in MODEL_IDS
            }
            title = f"C5 vs {method}/{group} | Fold {fold:02d} | {label_status}"
            if group in ("N1", "N2"):
                title += " | shuffled-label negative control | colors and metrics use true labels"
            make_pair_figure(c5, target, labels, title, PAIRED_DIR / f"{method}_{group}_fold{fold:02d}.png")

    scan_index = {
        (row.model, row.method, row.group, int(row.fold)): row.coordinate_path
        for row in scan.itertuples(index=False)
    }
    scan_groups = (
        ("A", [f"scan_a{alpha:.2f}_b{beta:.2f}" for alpha, beta in SCAN_A]),
        ("B", [f"scan_s{s:.2f}_g{gamma:.2f}" for s, gamma in SCAN_B]),
    )
    for method, groups in scan_groups:
        for group in groups:
            for fold in (7, 8):
                coords = {
                    model: np.load(scan_index[(model, method, group, fold)], allow_pickle=False)
                    for model in MODEL_IDS
                }
                identity = (
                    (method == "A" and group == "scan_a1.00_b0.00") or
                    (method == "B" and group == "scan_s1.00_g0.00")
                )
                label_status = (
                    "UNSUPERVISED IDENTITY / REFERENCE | no labels used" if identity else
                    "POST-HOC LABEL-GUIDED / EXPLORATORY" if method == "A" else
                    "SUPERVISED LABEL-AWARE TSNE / EXPLORATORY"
                )
                title = f"{method} {group} | Fold {fold:02d} | {label_status}"
                make_scan_figure(coords, labels, title, SCAN_DIR / f"{method}_{group}_fold{fold:02d}.png")
    print(json.dumps({
        "status": "FIGURES_RENDERED_FROM_CACHED_COORDINATES",
        "formal": len(list(FORMAL_DIR.glob("*.png"))),
        "paired": len(list(PAIRED_DIR.glob("*.png"))),
        "scan": len(list(SCAN_DIR.glob("*.png"))),
    }, indent=2))

    for method, group, display in (("A", "scan_a1.00_b0.00", "Method A identity to C5 | no labels used"),
                                   ("B", "scan_s1.00_g0.00", "Method B unmodified distances | no labels used")):
        for fold in (7, 8):
            coords = {}
            for model in MODEL_IDS:
                row_match = scan[(scan["model"] == model) & (scan["fold"] == fold)
                                 & (scan["method"] == method) & (scan["group"] == group)]
                coords[model] = np.load(row_match.iloc[0]["coordinate_path"], allow_pickle=False)
            title = f"{display} | Fold {fold:02d} | unsupervised reference"
            make_scan_figure(coords, labels, title, SCAN_DIR / f"{method}_{group}_fold{fold:02d}.png")


def aggregate(rows, fields):
    output = []
    grouped = {}
    for item in rows:
        grouped.setdefault(tuple(item[f] for f in fields), []).append(item)
    for key, members in sorted(grouped.items(), key=lambda x: tuple(str(v) for v in x[0])):
        item = dict(zip(fields, key)); item["n_folds"] = len(members)
        for metric in METRICS:
            values = np.asarray([float(m[metric]) for m in members if m.get(metric, "") not in ("", None)], dtype=float)
            if len(values):
                item[metric + "_mean"] = float(values.mean())
                item[metric + "_population_sd"] = float(values.std(ddof=0))
        output.append(item)
    return output


def cached_c5(context):
    path = COORD_DIR / f"C5_{context['model']}_fold{context['fold']:02d}.npy"
    meta_path = path.with_suffix(".json")
    pca_sha = sha_bytes(np.ascontiguousarray(context["pca50"], dtype=np.float32).tobytes())
    if path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text())
            coords = np.load(path, allow_pickle=False)
            if (coords.shape == (598, 2) and np.isfinite(coords).all()
                    and meta["pca_sha256"] == pca_sha
                    and meta["coordinate_sha256"] == sha_file(path)):
                return coords, float(meta["kl_divergence"]), 0.0, path
        except Exception:
            pass
    return None


def save_c5_cache(context, coords, kl, runtime):
    path, digest = save_coord(f"C5_{context['model']}_fold{context['fold']:02d}.npy", coords)
    metadata = {
        "model": context["model"], "fold": context["fold"],
        "pca_sha256": sha_bytes(np.ascontiguousarray(context["pca50"], dtype=np.float32).tobytes()),
        "coordinate_sha256": digest, "kl_divergence": float(kl), "runtime_sec": float(runtime),
        "params": {"perplexity": 100, "early_exaggeration": 48, "learning_rate": 200,
                   "metric": "euclidean", "init": "pca", "random_state": 0, "n_iter": 3000},
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return path


def b_cache_name(key):
    model, fold, s, gamma, label_tag = key
    return f"B_{model}_fold{fold:02d}_s{s:.2f}_g{gamma:.2f}_{label_tag}.npy"


def cached_b(context, key):
    path = COORD_DIR / b_cache_name(key)
    meta_path = path.with_suffix(".json")
    pca_sha = sha_bytes(np.ascontiguousarray(context["pca50"], dtype=np.float32).tobytes())
    if path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text())
            coords = np.load(path, allow_pickle=False)
            if (coords.shape == (598, 2) and np.isfinite(coords).all()
                    and meta["pca_sha256"] == pca_sha
                    and meta["coordinate_sha256"] == sha_file(path)):
                return {"coords": coords, "kl": float(meta["kl_divergence"]),
                        "runtime": 0.0, "scale": float(meta["d_scale"]),
                        "distance_sha256": meta["distance_sha256"], "path": path}
        except Exception:
            pass
    return None


def save_b_cache(context, key, result):
    coords, kl, runtime, scale, distance_sha = result
    path, digest = save_coord(b_cache_name(key), coords)
    label_sha = (sha_bytes(np.ascontiguousarray(context["labels"], dtype=np.int64).tobytes())
                 if key[4] == "true" else key[4])
    metadata = {
        "model": key[0], "fold": key[1], "s": key[2], "gamma": key[3], "label_set": key[4],
        "pca_sha256": sha_bytes(np.ascontiguousarray(context["pca50"], dtype=np.float32).tobytes()),
        "labels_sha256": label_sha, "coordinate_sha256": digest,
        "distance_sha256": distance_sha, "d_scale": float(scale),
        "kl_divergence": float(kl), "runtime_sec": float(runtime),
        "params": {"perplexity": 100, "early_exaggeration": 48, "learning_rate": 200,
                   "metric": "precomputed", "init": "random", "random_state": 0, "n_iter": 3000},
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {"coords": coords, "kl": float(kl), "runtime": float(runtime),
            "scale": float(scale), "distance_sha256": distance_sha, "path": path}


def main():
    contexts, patient_ids, labels = load_contexts()
    preprocess_contexts(contexts)
    COORD_DIR.mkdir(parents=True, exist_ok=True)
    FORMAL_DIR.mkdir(parents=True, exist_ok=True); PAIRED_DIR.mkdir(parents=True, exist_ok=True); SCAN_DIR.mkdir(parents=True, exist_ok=True)
    c5_coords, c5_kl, c5_runtime = {}, {}, {}
    missing_c5 = []
    for key, context in contexts.items():
        cached = cached_c5(context)
        if cached is None:
            missing_c5.append((key, context["pca50"]))
        else:
            c5_coords[key], c5_kl[key], c5_runtime[key] = cached[:3]
    if missing_c5:
        with ProcessPoolExecutor(max_workers=min(10, len(missing_c5))) as pool:
            futures = {pool.submit(fit_c5_task, task): task[0] for task in missing_c5}
            for future in as_completed(futures):
                key = futures[future]
                _, fitted = future.result()
                coords, kl, runtime = fitted
                save_c5_cache(contexts[key], coords, kl, runtime)
                c5_coords[key], c5_kl[key], c5_runtime[key] = coords, kl, runtime
                print(f"C5 {key[0]} fold={key[1]:02d} runtime={runtime:.1f}s", flush=True)
    permutation = np.random.default_rng(2027).permutation(len(labels))
    shuffled_labels = labels[permutation]
    if np.bincount(shuffled_labels, minlength=3).tolist() != [209, 315, 74]:
        raise RuntimeError("negative-control permutation changed class counts")
    mapping = [{"patient_index": int(i), "patient_id": str(patient_ids[i]), "true_label": int(labels[i]),
                "shuffled_label": int(shuffled_labels[i]), "source_patient_index": int(permutation[i])}
               for i in range(len(labels))]
    write_csv(EXP / "inputs/shuffled_label_mapping.csv", mapping)
    b_jobs = {}
    for model in MODEL_IDS:
        for fold in range(1, 11):
            for s, gamma in FORMAL_B.values():
                key = (model, fold, float(s), float(gamma), "true")
                b_jobs[key] = (contexts[(model, fold)]["pca50"], labels)
            key = (model, fold, 0.75, 0.5, "shuffle2027")
            b_jobs[key] = (contexts[(model, fold)]["pca50"], shuffled_labels)
    for model in MODEL_IDS:
        for fold in (7, 8):
            for s, gamma in SCAN_B:
                key = (model, fold, float(s), float(gamma), "true")
                b_jobs[key] = (contexts[(model, fold)]["pca50"], labels)
    b_results = {}
    missing_b = []
    for key, (pca50, used_labels) in b_jobs.items():
        cached = cached_b(contexts[(key[0], key[1])], key)
        if cached is None:
            missing_b.append((key, pca50, used_labels, key[2], key[3]))
        else:
            b_results[key] = cached
    if missing_b:
        print(f"METHOD_B_FITS_TO_RUN {len(missing_b)}", flush=True)
        with ProcessPoolExecutor(max_workers=min(10, len(missing_b))) as pool:
            futures = {pool.submit(fit_b_task, task): task[0] for task in missing_b}
            completed = 0
            for future in as_completed(futures):
                key = futures[future]
                try:
                    _, fitted = future.result()
                except Exception as exc:
                    task = next(item for item in missing_b if item[0] == key)
                    fitted = fit_method_b(task[1], task[2], task[3], task[4])
                    print(f"METHOD_B_RETRY {key} after {exc!r}", flush=True)
                b_results[key] = save_b_cache(contexts[(key[0], key[1])], key, fitted)
                completed += 1
                if completed % 20 == 0 or completed == len(futures):
                    print(f"METHOD_B_PROGRESS {completed}/{len(futures)}", flush=True)
    metric_cache = {}
    formal_rows, scan_rows = [], []
    for key, context in contexts.items():
        path = COORD_DIR / f"C5_{context['model']}_fold{context['fold']:02d}.npy"
        formal_rows.append(row(context, "C5", "C5", c5_coords[key], "none",
                               {"runtime_sec": c5_runtime[key]}, c5_kl[key], coord_path=path,
                               metric_cache=metric_cache))
    for model in MODEL_IDS:
        for fold in range(1, 11):
            context = contexts[(model, fold)]
            for group, (alpha, beta) in FORMAL_A.items():
                used_labels = shuffled_labels if group == "N1" else labels
                coords = method_a(c5_coords[(model, fold)], used_labels, alpha, beta)
                path, _ = save_coord(f"A_{model}_{group}_fold{fold:02d}.npy", coords)
                labels_source = ("shuffled_labels_seed_2027" if group == "N1" else
                                 "none_identity" if group == "P0" else "true_labels")
                formal_rows.append(row(context, "A", group, coords, labels_source,
                                       {"alpha": alpha, "beta": beta, "runtime_sec": 0.0},
                                       coord_path=path, metric_cache=metric_cache))
            # N1 is separate from P0-P9 and uses the fixed patient-level permutation.
            coords = method_a(c5_coords[(model, fold)], shuffled_labels, 0.65, 0.5)
            path, _ = save_coord(f"A_{model}_N1_fold{fold:02d}.npy", coords)
            formal_rows.append(row(context, "A", "N1", coords, "shuffled_labels_seed_2027",
                                   {"alpha": 0.65, "beta": 0.5, "runtime_sec": 0.0},
                                   coord_path=path, metric_cache=metric_cache))
            for group, (s, gamma) in FORMAL_B.items():
                fit = b_results[(model, fold, float(s), float(gamma), "true")]
                formal_rows.append(row(context, "B", group, fit["coords"],
                                       "none_distance_identity" if group == "S0" else "true_labels",
                                       {"s": s, "gamma": gamma, "runtime_sec": fit["runtime"]},
                                       fit["kl"], fit["scale"], fit["path"], metric_cache))
            fit = b_results[(model, fold, 0.75, 0.5, "shuffle2027")]
            formal_rows.append(row(context, "B", "N2", fit["coords"], "shuffled_labels_seed_2027",
                                   {"s": 0.75, "gamma": 0.5, "runtime_sec": fit["runtime"]},
                                   fit["kl"], fit["scale"], fit["path"], metric_cache))
    for model in MODEL_IDS:
        for fold in (7, 8):
            context = contexts[(model, fold)]
            for alpha, beta in SCAN_A:
                coords = method_a(c5_coords[(model, fold)], labels, alpha, beta)
                path, _ = save_coord(f"A_scan_{model}_fold{fold:02d}_a{alpha:.2f}_b{beta:.2f}.npy", coords)
                labels_source = "none_identity" if (alpha, beta) == (1.0, 0.0) else "true_labels"
                scan_rows.append(row(context, "A", f"scan_a{alpha:.2f}_b{beta:.2f}", coords, labels_source,
                                     {"alpha": alpha, "beta": beta, "runtime_sec": 0.0},
                                     coord_path=path, metric_cache=metric_cache))
            for s, gamma in SCAN_B:
                fit = b_results[(model, fold, float(s), float(gamma), "true")]
                scan_rows.append(row(context, "B", f"scan_s{s:.2f}_g{gamma:.2f}", fit["coords"],
                                     "none_distance_identity" if (s, gamma) == (1.0, 0.0) else "true_labels",
                                     {"s": s, "gamma": gamma, "runtime_sec": fit["runtime"]},
                                     fit["kl"], fit["scale"], fit["path"], metric_cache))
    if len(formal_rows) != 460 or len(scan_rows) != 200:
        raise RuntimeError(f"row counts are formal={len(formal_rows)} scan={len(scan_rows)}")
    formal_summary = aggregate(formal_rows, ["model", "method", "group"])
    scan_summary = aggregate(scan_rows, ["model", "method", "group"])
    write_csv(EXP / "results/formal_metrics.csv", formal_rows)
    write_csv(EXP / "results/formal_summary.csv", formal_summary)
    write_csv(EXP / "results/scan_metrics.csv", scan_rows)
    write_csv(EXP / "results/scan_summary.csv", scan_summary)
    formal_index = {(r["model"], r["method"], r["group"], int(r["fold"])): r for r in formal_rows}
    paired = []
    paired_groups = [("A", g) for g in FORMAL_A] + [("A", "N1")] + [("B", g) for g in FORMAL_B] + [("B", "N2")]
    for method, group in paired_groups:
        for fold in range(1, 11):
            target_map = {m: np.load(formal_index[(m, method, group, fold)]["coordinate_path"], allow_pickle=False) for m in MODEL_IDS}
            c5_map = {m: c5_coords[(m, fold)] for m in MODEL_IDS}
            make_pair_figure(c5_map, target_map, labels,
                             f"C5 vs {method}/{group} | Fold {fold:02} | " +
                             ("POST-HOC LABEL-GUIDED / EXPLORATORY" if method == "A" and group != "P0" else
                              "SUPERVISED LABEL-AWARE TSNE / EXPLORATORY" if method == "B" and group != "S0" else "UNSUPERVISED IDENTITY / REFERENCE"),
                             PAIRED_DIR / f"{method}_{group}_fold{fold:02d}.png")
            for model in MODEL_IDS:
                base = formal_index[(model, "C5", "C5", fold)]
                target = formal_index[(model, method, group, fold)]
                item = {"comparison": f"C5_vs_{method}_{group}", "model": model, "fold": fold,
                        "reference_group": "C5", "target_group": group}
                for metric in METRICS:
                    if base.get(metric, "") not in ("", None) and target.get(metric, "") not in ("", None):
                        item["delta_" + metric] = float(target[metric]) - float(base[metric])
                paired.append(item)
    # Direct same-fold DReSP minus SPromptGL comparison for every formal group.
    for method, group in [("C5", "C5")] + paired_groups:
        for fold in range(1, 11):
            item = {"comparison": f"DReSP_minus_SPromptGL_{method}_{group}", "fold": fold,
                    "reference_model": "SPromptGL", "target_model": "DReSP", "method": method, "group": group}
            for metric in METRICS:
                left = formal_index[("DReSP", method, group, fold)].get(metric, "")
                right = formal_index[("SPromptGL", method, group, fold)].get(metric, "")
                if left not in ("", None) and right not in ("", None):
                    item["delta_" + metric] = float(left) - float(right)
            paired.append(item)
    write_csv(EXP / "results/paired_comparisons.csv", paired)
    # Formal figures are one horizontal 1x2 figure for every fold/configuration.
    figure_groups = [("C5", "C5")] + paired_groups
    for method, group in figure_groups:
        for fold in range(1, 11):
            coords = {}
            for model in MODEL_IDS:
                if method == "C5": coords[model] = c5_coords[(model, fold)]
                else: coords[model] = np.load(formal_index[(model, method, group, fold)]["coordinate_path"], allow_pickle=False)
            if method == "C5": title = f"C5 | UNSUPERVISED | Fold {fold:02d}"
            elif method == "A" and group == "P0": title = f"Method A P0 | identity to unsupervised C5 | no labels used | Fold {fold:02d}"
            elif method == "A": title = f"Method A {group} | POST-HOC LABEL-GUIDED / EXPLORATORY | Fold {fold:02d}"
            elif group == "S0": title = f"Method B S0 | unmodified distances / random-init reference | Fold {fold:02d}"
            else: title = f"Method B {group} | SUPERVISED LABEL-AWARE TSNE / EXPLORATORY | Fold {fold:02d}"
            if group in ("N1", "N2"): title += " | SHUFFLED-LABEL NEGATIVE CONTROL"
            make_formal_figure(coords, labels, title, FORMAL_DIR / f"{method}_{group}_fold{fold:02d}.png")
    # Scan figures are 1x2 and use 300 DPI.
    scan_index = {(r["model"], r["method"], r["group"], int(r["fold"])): r for r in scan_rows}
    for method, groups in (("A", [f"scan_a{a:.2f}_b{b:.2f}" for a, b in SCAN_A]), ("B", [f"scan_s{s:.2f}_g{g:.2f}" for s, g in SCAN_B])):
        for group in groups:
            for fold in (7, 8):
                coords = {m: np.load(scan_index[(m, method, group, fold)]["coordinate_path"], allow_pickle=False) for m in MODEL_IDS}
                identity = ((method == "A" and group == "scan_a1.00_b0.00")
                            or (method == "B" and group == "scan_s1.00_g0.00"))
                label_status = "UNSUPERVISED IDENTITY / REFERENCE | no labels used" if identity else (
                    "POST-HOC LABEL-GUIDED / EXPLORATORY" if method == "A" else
                    "SUPERVISED LABEL-AWARE TSNE / EXPLORATORY")
                title = f"{method} {group} | Fold {fold:02d} | {label_status}"
                make_scan_figure(coords, labels, title, SCAN_DIR / f"{method}_{group}_fold{fold:02d}.png")
    counts = {"formal_records": len(formal_rows), "scan_records": len(scan_rows),
              "formal_png": len(list(FORMAL_DIR.glob("*.png"))), "paired_png": len(list(PAIRED_DIR.glob("*.png"))),
              "scan_png": len(list(SCAN_DIR.glob("*.png"))), "coordinate_npy": len(list(COORD_DIR.glob("*.npy")))}
    (EXP / "results/run_summary.json").write_text(json.dumps({"status": "PASS", "counts": counts}, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repair-label-titles", action="store_true")
    parser.add_argument("--render-figures-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.repair_label_titles:
        repair_label_titles()
    elif arguments.render_figures_only:
        render_cached_figures()
    else:
        main()
