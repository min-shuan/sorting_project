"""

量化評估與實驗流程

"""
import csv
from pathlib import Path

import numpy as np

from common import config

from common.metrics import (
    execution_time,
    calculate_sorting_correctness,
    calculate_element_preservation
)

from common.image_loader import (
    get_image_paths,
    get_grayscale,
    sample_image_paths
)

from applications.heap.quality_ranking import (
    rank_patches,
    get_top_k,
    get_bottom_k
)

from applications.heap.visualization import (
    visualize_all_features,
    plot_execution_time,
    plot_score_comparison,
    save_figures
)

from applications.heap.patch_extractor import extract_patches
from applications.heap.quality_features import extract_quality_features

FEATURE_NAMES = (
    "variance",
    "entropy",
    "sharpness"
)

# 測量 Heap Sort 排名的平均執行時間
def measure_ranking_time(patches, feature, repeats=30):

    if repeats <= 0:
        raise ValueError("repeats must be positive")

    execution_times = []

    for _ in range(repeats):
        elapsed_time = execution_time(
            lambda data: rank_patches(data, feature),
            patches
        )

        execution_times.append(elapsed_time)

    return float(np.mean(execution_times))

# 評估前 K 名 Patch 的一致程度
def evaluate_top_k_agreement(patches, ranked, feature, k):

    if not 1 <= k <= len(patches):
        raise ValueError("k must be between 1 and len(patches)")

    expected = sorted(
        patches,
        key=lambda x: (x[feature], x["y"], x["x"]),
        reverse=True
    )

    predicted_top_k = {
        (x["x"], x["y"]) for x in ranked[:k]
    }

    reference_top_k = {
        (x["x"], x["y"]) for x in expected[:k]
    }

    return len(predicted_top_k & reference_top_k) / k

# 計算特徵分數的統計資料
def calculate_score_statistics(ranked, feature, k):
    scores = [x[feature] for x in ranked]

    top_k = get_top_k(ranked, k) 
    bottom_k = get_bottom_k(ranked, k)

    top_scores = [x[feature] for x in top_k]
    bottom_scores = [x[feature] for x in bottom_k]

    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "max": float(np.max(scores)),
        "min": float(np.min(scores)),
        "median": float(np.median(scores)),
        "top_k_mean": float(np.mean(top_scores)),
        "bottom_k_mean": float(np.mean(bottom_scores))
    }

# 整合指定特徵的排名評估結果
def evaluate_ranking(patches, feature, k=5, repeats=30, ranked=None):
    if not 1 <= k <= len(patches):
        raise ValueError("k must be between 1 and len(patches)")

    # 使用 Heap Sort 進行排名
    if ranked is None:
        ranked = rank_patches(patches, feature)

    # 計算平均排名執行時間
    ranking_time = measure_ranking_time(patches, feature, repeats)

    # 驗證排序正確性
    correctness = calculate_sorting_correctness(patches, ranked, key=lambda x: (x[feature], x["y"], x["x"]), reverse=True)

    # 驗證元素完整性
    preservation = calculate_element_preservation(patches, ranked, key=lambda x: (x["x"], x["y"]))
    
    # 計算 Top-K 一致性
    agreement = evaluate_top_k_agreement(patches, ranked, feature, k)
    
    # 計算特徵分數統計資料
    statistics = calculate_score_statistics(ranked, feature, k)

    return {
        "feature": feature,
        "num_patches": len(patches),
        "k": k,
        "execution_time": ranking_time,
        "sorting_correctness": correctness,
        "element_preservation": preservation,
        "top_k_agreement": agreement,
        **statistics
    }

# 執行單張影像的完整排名實驗
def run_single_image_experiment(image_path, k=5, repeats=config.NUM_TRIALS):
    image_path = Path(image_path)
    
    # 讀取灰階影像
    image = get_grayscale(image_path)

    # 切割影像
    patches = extract_patches(image)

    if not 1 <= k <= len(patches):
        raise ValueError(
            "k must be between 1 and len(patches)"
        )
    
    # 計算每個 Patch 的品質特徵
    for x in patches:
        features = extract_quality_features(x["patch"])
        x.update(features)

    # 儲存三種特徵的排行榜
    rankings = {}

    # 儲存三種特徵的評估結果
    results = []

    # 分別進行三種特徵的排名評估
    for feature in FEATURE_NAMES:
        ranked = rank_patches(patches, feature)

        rankings[feature] = ranked

        result = evaluate_ranking(
            patches,
            feature,
            k=k,
            repeats=repeats,
            ranked=ranked
        )

        result["image_name"] = image_path.name

        results.append(result)

    return {
        "image_name": image_path.name,
        "image": image,
        "patches": patches,
        "rankings": rankings,
        "results": results
    }

# 執行多張影像的批次實驗
def run_batch_experiment(image_paths, k=5, repeats=config.NUM_TRIALS):
    if len(image_paths) == 0:
        raise ValueError("image_paths must not be empty")

    experiments = []

    total_images = len(image_paths)

    for index, image_path in enumerate(image_paths, start=1):
        print(f"[{index}/{total_images}] " f"Processing {Path(image_path).name}")

        experiment = run_single_image_experiment(image_path, k=k, repeats=repeats)

        experiments.append(experiment)

    return experiments

# 儲存所有 Patch 的品質特徵
def save_patch_features(experiments, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "image_name",
        "x",
        "y",
        "variance",
        "entropy",
        "sharpness"
    ]

    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()

        for experiment in experiments:

            for patch in experiment["patches"]:

                writer.writerow({
                    "image_name": experiment["image_name"],
                    "x": patch["x"],
                    "y": patch["y"],
                    "variance": patch["variance"],
                    "entropy": patch["entropy"],
                    "sharpness": patch["sharpness"]
                })

# 儲存三種特徵的完整排行榜
def save_rankings(experiments, output_dir):

    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "image_name",
        "rank",
        "x",
        "y",
        "score"
    ]

    for feature in FEATURE_NAMES:
        output_path = output_dir / f"{feature}.csv"

        with open(output_path, "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)

            writer.writeheader()

            for experiment in experiments:
                ranked = experiment["rankings"][feature]

                for rank, patch in enumerate(ranked, start=1):
                    writer.writerow({
                        "image_name": experiment["image_name"],
                        "rank": rank,
                        "x": patch["x"],
                        "y": patch["y"],
                        "score": patch[feature]
                    })

# 儲存所有影像的排名評估結果
def save_experiment_results(experiments, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "image_name",
        "feature",
        "num_patches",
        "k",
        "execution_time",
        "sorting_correctness",
        "element_preservation",
        "top_k_agreement",
        "mean",
        "std",
        "max",
        "min",
        "median",
        "top_k_mean",
        "bottom_k_mean"
    ]

    with open(output_path, "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for experiment in experiments:
            for result in experiment["results"]:
                writer.writerow(result)

# 彙整所有影像的實驗評估結果
def summarize_results(experiments):
    if len(experiments) == 0:
        raise ValueError("experiments must not be empty")

    summary = {}

    for feature in FEATURE_NAMES:
        feature_results = [
            result
            for experiment in experiments
            for result in experiment["results"]
            if result["feature"] == feature
        ]

        if len(feature_results) == 0:
            raise ValueError(
                f"No results found for {feature}"
            )

        times = [
            x["execution_time"]
            for x in feature_results
        ]

        summary[feature] = {
            "num_images": len(feature_results),

            "mean_execution_time": float(
                np.mean(times)
            ),

            "std_execution_time": float(
                np.std(times)
            ),

            "sorting_correctness_rate": float(
                np.mean([
                    x["sorting_correctness"]
                    for x in feature_results
                ])
            ),

            "element_preservation_rate": float(
                np.mean([
                    x["element_preservation"]
                    for x in feature_results
                ])
            ),

            "mean_top_k_agreement": float(
                np.mean([
                    x["top_k_agreement"]
                    for x in feature_results
                ])
            ),

            "mean_score": float(
                np.mean([
                    x["mean"]
                    for x in feature_results
                ])
            ),

            "mean_top_k_score": float(
                np.mean([
                    x["top_k_mean"]
                    for x in feature_results
                ])
            ),

            "mean_bottom_k_score": float(
                np.mean([
                    x["bottom_k_mean"]
                    for x in feature_results
                ])
            )
        }

    return summary

# Heap Sort 完整實驗入口
def main(num_images=config.NUM_TEST_IMAGES, k=5, repeats=config.NUM_TRIALS, seed=config.RANDOM_SEED, num_visualizations=1):
    if not 0 <= num_visualizations <= num_images:
        raise ValueError(
            "num_visualizations must be between "
            "0 and num_images"
        )

    # 1. 取得實驗影像
    image_paths = get_image_paths(config.DATASET_DIR / "images")

    selected_paths = sample_image_paths(
        image_paths,
        num_samples=num_images,
        seed=seed
    )

    print("========== Heap Sort Experiment ==========")

    print(f"Dataset size: {len(image_paths)}")
    print(f"Selected images: {len(selected_paths)}")
    print(f"Random seed: {seed}")
    print(f"Patch size: {config.PATCH_SIZE}")
    print(f"Patch stride: {config.PATCH_STRIDE}")
    print(f"Top-K: {k}")
    print(f"Timing repeats: {repeats}")

    # 2. 執行批次實驗
    experiments = run_batch_experiment(selected_paths, k=k, repeats=repeats)

    # 3. 設定輸出路徑
    output_dir = config.HEAP_OUTPUT

    rankings_dir = output_dir / "rankings"
    figures_dir = output_dir / "figures"

    # 4. 儲存 CSV 結果
    save_patch_features(experiments, output_dir / "features.csv")
    save_rankings(experiments, rankings_dir)
    save_experiment_results(experiments, output_dir / "results.csv")

    print("\nCSV files saved.")

    # 5. 計算整體實驗統計資料
    summary = summarize_results(experiments)

    print("\n========== Experiment Summary ==========")

    for feature, statistics in summary.items():
        print(f"\nFeature: {feature}")

        for name, value in statistics.items():
            if name == "num_images":
                print(f"{name}: {value}")
            elif name in ("mean_execution_time", "std_execution_time"):
                print(f"{name}: {value * 1000:.6f} ms")
            elif name in ("sorting_correctness_rate", "element_preservation_rate"):
                print(f"{name}: {value:.2%}")
            else:
                print(f"{name}: {value:.4f}")

    # 6. 代表性影像視覺化
    for experiment in experiments[:num_visualizations]:
        image_name = Path(experiment["image_name"]).stem

        print(f"\nVisualizing {image_name}")

        figures = visualize_all_features(
            experiment["image"],
            experiment["patches"],
            k=k,
            stride=config.PATCH_STRIDE,
            rankings=experiment["rankings"]
        )

        save_figures(figures, figures_dir / image_name
        )

    # 7. 整體實驗結果視覺化
    summary_figures = {
        "execution_time": plot_execution_time(summary),
        "score_comparison": plot_score_comparison(summary)
    }

    save_figures(summary_figures, figures_dir)

    print("\nFigures saved.")
    print("\n========== Experiment Completed ==========")
    print(f"Output directory: {output_dir}")

    return experiments, summary

if __name__ == "__main__":
    main()