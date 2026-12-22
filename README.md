# Indonesia Socio-Economic Regional Clustering (K-Means in Python)

> **Origin & Upgrade:** Ported from an academic R CRISP-DM data mining project into a production-clean Python pipeline (`Scikit-learn`, `Pandas`, `Seaborn`, `Plotly`) with automated cluster profiling, PCA 2D visualization, and unit testing.

## Problem & Objective
Mengelompokkan Kabupaten dan Kota di Indonesia berdasarkan indikator sosial-ekonomi utama untuk mendukung analisis disparitas pembangunan daerah serta pengambilan keputusan berbasis segmentasi wilayah.

## Methodology (CRISP-DM)
1. **Business & Data Understanding:** Eksplorasi 11 indikator sosial-ekonomi (`pdrb_perkapita`, `kemiskinan`, `pengangguran`, `ipm`, `kepadatan_penduduk`, `rasio_sekolah`, `harapan_hidup`, `akses_internet`, `tenaga_kerja_industri`, `pertumbuhan_ekonomi`, `belanja_daerah`).
2. **Data Preparation:** Validasi missing value, seleksi 6 fitur diskriminan utama, dan standardisasi Z-Score (`StandardScaler`).
3. **Modeling:** Evaluasi jumlah cluster optimal $K \in [2, 10]$ menggunakan **Elbow Method (WCSS)** dan **Average Silhouette Width**, dilanjutkan dengan **K-Means ($K=3$)**.
4. **Evaluation & Profiling:** Validasi kualitas cluster menggunakan koefisien Silhouette, reduksi dimensi **PCA 2D** (statis & interaktif), serta penamaan segmen otomatis (*Wilayah Maju*, *Wilayah Berkembang*, *Wilayah Tertinggal*).

## Quickstart
```bash
pip install -r requirements.txt
python -m src.clustering
pytest -q
```

## Generated Artifacts
- `artifacts/eda_distributions.png` & `artifacts/eda_boxplots.png`
- `artifacts/correlation_heatmap.png` & `artifacts/scatter_key_variables.png`
- `artifacts/optimal_k_elbow_silhouette.png`
- `artifacts/pca_clusters_2d.png` & `artifacts/interactive_clusters_pca.html`
- `artifacts/silhouette_plot.png`
- `artifacts/cluster_profiles.csv` & `artifacts/cluster_summary.json`
