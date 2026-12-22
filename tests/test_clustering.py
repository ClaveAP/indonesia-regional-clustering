from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.clustering import load_and_clean_data, run_clustering_pipeline


def test_dataset_clean():
    df = load_and_clean_data()
    assert len(df) > 100
    assert df.isna().sum().sum() == 0


def test_clustering_pipeline(tmp_path: Path):
    summary = run_clustering_pipeline(out_dir=tmp_path, n_clusters=3)
    assert summary["n_clusters"] == 3
    assert summary["silhouette_avg"] > 0.2
    assert sum(summary["cluster_counts"].values()) == summary["n_observations"]
    assert (tmp_path / "pca_clusters_2d.png").exists()
    assert (tmp_path / "interactive_clusters_pca.html").exists()
    assert (tmp_path / "cluster_summary.json").exists()
