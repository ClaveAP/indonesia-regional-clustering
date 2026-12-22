"""Socio-economic K-Means clustering pipeline for Indonesian regencies and cities.

Ported and enhanced from the original R CRISP-DM coursework into modular Python
with scikit-learn, Seaborn, Matplotlib, and interactive Plotly outputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "dataset_cluster_kabupaten_kota_indonesia.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

EDA_NUMERIC_COLS = [
    "pdrb_perkapita",
    "kemiskinan",
    "pengangguran",
    "ipm",
    "kepadatan_penduduk",
    "rasio_sekolah",
    "harapan_hidup",
    "akses_internet",
    "tenaga_kerja_industri",
    "pertumbuhan_ekonomi",
    "belanja_daerah",
]

CLUSTER_FEATURES = [
    "pdrb_perkapita",
    "kemiskinan",
    "pengangguran",
    "ipm",
    "akses_internet",
    "tenaga_kerja_industri",
]

CLUSTER_PALETTE = {
    "Wilayah Tertinggal": "#E74C3C",
    "Wilayah Berkembang": "#2ECC71",
    "Wilayah Maju": "#3498DB",
}


def load_and_clean_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load regional socio-economic dataset and drop rows with missing values."""
    df = pd.read_csv(csv_path)
    df_clean = df.dropna().reset_index(drop=True)
    return df_clean


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Min, Max, Mean, Median, and SD for numeric EDA variables."""
    stats = pd.DataFrame({
        "Min": df[EDA_NUMERIC_COLS].min().round(2),
        "Max": df[EDA_NUMERIC_COLS].max().round(2),
        "Mean": df[EDA_NUMERIC_COLS].mean().round(2),
        "Median": df[EDA_NUMERIC_COLS].median().round(2),
        "SD": df[EDA_NUMERIC_COLS].std().round(2),
    })
    return stats


def generate_eda_plots(df: pd.DataFrame, out_dir: Path = ARTIFACTS_DIR) -> None:
    """Generate distribution histograms, boxplots, correlation heatmap, and scatter plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Histograms
    fig, axes = plt.subplots(4, 3, figsize=(15, 14), layout="constrained")
    axes_flat = axes.flatten()
    for idx, col in enumerate(EDA_NUMERIC_COLS):
        sns.histplot(df[col], bins=25, kde=True, ax=axes_flat[idx], color="#2C7BB6")
        axes_flat[idx].set_title(col, fontweight="bold")
        axes_flat[idx].set_xlabel("")
    axes_flat[-1].axis("off")
    fig.suptitle("Distribusi Variabel Numerik Kabupaten/Kota di Indonesia", fontsize=14, fontweight="bold")
    fig.savefig(out_dir / "eda_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Boxplots
    fig, axes = plt.subplots(4, 3, figsize=(15, 14), layout="constrained")
    axes_flat = axes.flatten()
    for idx, col in enumerate(EDA_NUMERIC_COLS):
        sns.boxplot(y=df[col], ax=axes_flat[idx], color="#74ADD1", flierprops={"markerfacecolor": "red"})
        axes_flat[idx].set_title(col, fontweight="bold")
        axes_flat[idx].set_ylabel("")
    axes_flat[-1].axis("off")
    fig.suptitle("Boxplot Identifikasi Sebaran & Outlier Variabel Numerik", fontsize=14, fontweight="bold")
    fig.savefig(out_dir / "eda_boxplots.png", dpi=150)
    plt.close(fig)

    # 3. Correlation Heatmap
    corr = df[EDA_NUMERIC_COLS].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Heatmap Korelasi Antar Variabel Sosial-Ekonomi", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 4. Key Scatter Plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    pairs = [
        ("pdrb_perkapita", "ipm", "PDRB per Kapita vs IPM"),
        ("kemiskinan", "ipm", "Kemiskinan (%) vs IPM"),
        ("akses_internet", "ipm", "Akses Internet (%) vs IPM"),
        ("pdrb_perkapita", "kemiskinan", "PDRB per Kapita vs Kemiskinan (%)"),
    ]
    for ax, (x_col, y_col, title) in zip(axes.flatten(), pairs):
        sns.scatterplot(
            data=df,
            x=x_col,
            y=y_col,
            hue="jenis",
            palette={"Kabupaten": "#E74C3C", "Kota": "#3498DB"},
            alpha=0.7,
            ax=ax,
        )
        ax.set_title(title, fontweight="bold")
    fig.suptitle("Scatter Plot Variabel Kunci berdasarkan Jenis Wilayah", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "scatter_key_variables.png", dpi=150)
    plt.close(fig)


def evaluate_optimal_k(
    x_scaled: np.ndarray,
    k_range: range = range(2, 11),
    out_dir: Path = ARTIFACTS_DIR,
) -> dict[str, list[float]]:
    """Evaluate WCSS (Elbow) and Silhouette width across candidate cluster counts."""
    wcss: list[float] = []
    silhouettes: list[float] = []

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=25, max_iter=100, random_state=123)
        labels = km.fit_predict(x_scaled)
        wcss.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(x_scaled, labels)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ks = list(k_range)

    ax1.plot(ks, wcss, marker="o", color="#2C3E50", linewidth=2)
    ax1.axvline(3, linestyle="--", color="#E74C3C", linewidth=1.5, label="Selected K=3")
    ax1.set_title("Elbow Method (WCSS)", fontweight="bold")
    ax1.set_xlabel("Jumlah Cluster (K)")
    ax1.set_ylabel("Within-Cluster Sum of Squares")
    ax1.legend()

    ax2.plot(ks, silhouettes, marker="s", color="#27AE60", linewidth=2)
    best_k = ks[int(np.argmax(silhouettes))]
    ax2.axvline(best_k, linestyle="--", color="#2C3E50", linewidth=1.5, label=f"Peak Silhouette K={best_k}")
    ax2.set_title("Average Silhouette Score", fontweight="bold")
    ax2.set_xlabel("Jumlah Cluster (K)")
    ax2.set_ylabel("Silhouette Score")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "optimal_k_elbow_silhouette.png", dpi=150)
    plt.close(fig)

    return {"k": ks, "wcss": wcss, "silhouette": silhouettes}


def _assign_cluster_names(df_clustered: pd.DataFrame) -> dict[int, str]:
    """Order cluster IDs by composite development index (PDRB + IPM - Kemiskinan)."""
    profile = df_clustered.groupby("cluster_id")[["pdrb_perkapita", "ipm", "kemiskinan"]].mean()
    # Higher PDRB & IPM and lower poverty rank higher
    score = (
        profile["pdrb_perkapita"].rank()
        + profile["ipm"].rank()
        - profile["kemiskinan"].rank()
    )
    ordered_ids = score.sort_values().index.tolist()
    labels = ["Wilayah Tertinggal", "Wilayah Berkembang", "Wilayah Maju"]
    return {cid: labels[idx] for idx, cid in enumerate(ordered_ids)}


def run_clustering_pipeline(
    csv_path: Path = DATA_PATH,
    out_dir: Path = ARTIFACTS_DIR,
    n_clusters: int = 3,
) -> dict[str, Any]:
    """Execute end-to-end CRISP-DM K-Means clustering pipeline and export artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_and_clean_data(csv_path)
    desc_stats = compute_descriptive_stats(df)
    desc_stats.to_csv(out_dir / "descriptive_stats.csv")

    generate_eda_plots(df, out_dir)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[CLUSTER_FEATURES])

    k_eval = evaluate_optimal_k(x_scaled, out_dir=out_dir)

    km = KMeans(n_clusters=n_clusters, n_init=25, max_iter=100, random_state=123)
    df["cluster_id"] = km.fit_predict(x_scaled)

    cluster_name_map = _assign_cluster_names(df)
    df["nama_cluster"] = df["cluster_id"].map(cluster_name_map)

    sil_avg = float(silhouette_score(x_scaled, df["cluster_id"]))
    sil_vals = silhouette_samples(x_scaled, df["cluster_id"])
    df["silhouette_sample"] = sil_vals

    # PCA 2D visualization
    pca = PCA(n_components=2, random_state=123)
    pcs = pca.fit_transform(x_scaled)
    df["pca_1"] = pcs[:, 0]
    df["pca_2"] = pcs[:, 1]
    explained = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(
        data=df,
        x="pca_1",
        y="pca_2",
        hue="nama_cluster",
        palette=CLUSTER_PALETTE,
        s=65,
        alpha=0.85,
        ax=ax,
    )
    ax.set_title(
        f"Visualisasi Cluster K-Means (K={n_clusters}) pada Proyeksi PCA 2D\n"
        f"Explained Variance: PC1={explained[0]*100:.1f}%, PC2={explained[1]*100:.1f}%",
        fontweight="bold",
    )
    ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}% variance)")
    fig.tight_layout()
    fig.savefig(out_dir / "pca_clusters_2d.png", dpi=150)
    plt.close(fig)

    # Interactive Plotly chart
    fig_px = px.scatter(
        df,
        x="pca_1",
        y="pca_2",
        color="nama_cluster",
        color_discrete_map=CLUSTER_PALETTE,
        hover_data=["wilayah", "provinsi", "jenis", "pdrb_perkapita", "ipm", "kemiskinan"],
        title=f"Segmentasi Wilayah Indonesia (K-Means K={n_clusters}, Silhouette={sil_avg:.3f})",
        labels={"pca_1": f"PC1 ({explained[0]*100:.1f}%)", "pca_2": f"PC2 ({explained[1]*100:.1f}%)"},
    )
    fig_px.write_html(out_dir / "interactive_clusters_pca.html")

    # Silhouette plot
    fig, ax = plt.subplots(figsize=(9, 6))
    y_lower = 10
    for name in ["Wilayah Tertinggal", "Wilayah Berkembang", "Wilayah Maju"]:
        vals = np.sort(df.loc[df["nama_cluster"] == name, "silhouette_sample"].values)
        size = len(vals)
        y_upper = y_lower + size
        ax.fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            vals,
            facecolor=CLUSTER_PALETTE[name],
            alpha=0.8,
            label=f"{name} (n={size}, avg={vals.mean():.3f})",
        )
        y_lower = y_upper + 10
    ax.axvline(sil_avg, color="black", linestyle="--", label=f"Overall Avg ({sil_avg:.3f})")
    ax.set_title("Plot Silhouette — Evaluasi Kualitas Cluster", fontweight="bold")
    ax.set_xlabel("Silhouette Coefficient")
    ax.set_ylabel("Wilayah")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "silhouette_plot.png", dpi=150)
    plt.close(fig)

    # Cluster profiles
    profile = (
        df.groupby("nama_cluster")[CLUSTER_FEATURES]
        .mean()
        .round(2)
        .assign(jumlah_wilayah=df.groupby("nama_cluster").size())
    )
    profile.to_csv(out_dir / "cluster_profiles.csv")
    df.to_csv(out_dir / "clustered_regions.csv", index=False)

    # Total SS & Between SS ratio
    total_ss = float(np.sum((x_scaled - x_scaled.mean(axis=0)) ** 2))
    wcss = float(km.inertia_)
    between_ss = total_ss - wcss

    summary = {
        "n_observations": int(len(df)),
        "n_clusters": int(n_clusters),
        "features": CLUSTER_FEATURES,
        "silhouette_avg": round(sil_avg, 4),
        "wcss": round(wcss, 4),
        "between_ss_ratio_pct": round((between_ss / total_ss) * 100, 2),
        "pca_explained_variance_pct": [round(float(v * 100), 2) for v in explained],
        "cluster_counts": df["nama_cluster"].value_counts().to_dict(),
        "optimal_k_eval": k_eval,
    }
    (out_dir / "cluster_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_clustering_pipeline()
    print(json.dumps(result, indent=2))
