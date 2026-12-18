"""

影像及圖表視覺化

"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle
from common import config

from applications.heap.quality_ranking import (
    rank_patches, 
    get_top_k, 
    get_bottom_k
)

# 在原始影像上標示 Top-K 與 Bottom-K Patch
def plot_patch_locations(image, ranked, feature, k=5):
    if not 1 <= k <= len(ranked):
        raise ValueError("k must be between 1 and len(ranked)")

    # 取得最高分與最低分的 K 個 Patch
    top_k = get_top_k(ranked, k)
    bottom_k = get_bottom_k(ranked, k)

    # 建立繪圖區域
    fig, ax = plt.subplots(figsize=(10, 7))

    # 顯示原始灰階影像
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)

    # 標示 Top-K Patch
    for i, patch in enumerate(top_k, start=1):
        x = patch["x"]
        y = patch["y"]

        height, width = patch["patch"].shape

        rect = Rectangle(
            (x - 0.5, y - 0.5), 
            width, 
            height,
            linewidth=1.5,
            edgecolor='red',
            facecolor='none',
            label="Top-K" if i == 1 else None
        )

        ax.add_patch(rect)

        ax.text(
            x + 2,
            y + 2,
            f"T{i}",
            color='red',
            fontsize=8,
            verticalalignment='top',
        )

    # 標示 Bottom-K Patch
    for i, patch in enumerate(bottom_k, start=1):
        x = patch["x"]
        y = patch["y"]

        height, width = patch["patch"].shape

        rect = Rectangle(
            (x - 0.5, y - 0.5), 
            width, 
            height,
            linewidth=1.5,
            edgecolor='blue',
            facecolor='none',
            label="Bottom-K" if i == 1 else None
        )

        ax.add_patch(rect)

        ax.text(
            x + 2,
            y + 2,
            f"B{i}",
            color='blue',
            fontsize=8,
            verticalalignment='top',
        )

    ax.set_title(f"{feature.capitalize()} - Top-{k} and Bottom-{k}")
    ax.legend(loc="upper right")
    ax.axis("off")
    fig.tight_layout()

    return fig

# 顯示 Top-K 與 Bottom-K Patch 排行榜
def plot_patch_ranking(ranked, feature, k=5):

    if not 1 <= k <= len(ranked):
        raise ValueError("k must be between 1 and len(ranked)")

    top_k = get_top_k(ranked, k)
    bottom_k = get_bottom_k(ranked, k)

    # 建立兩列、K 欄的繪圖區域
    fig, axes = plt.subplots(
        2,
        k,
        figsize=(3 * k, 7),
        squeeze=False
    )

    # 顯示 Top-K Patch
    for i, patch in enumerate(top_k):
        ax = axes[0, i]

        ax.imshow(
            patch["patch"],
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.set_title(
            f"Top {i + 1}\n"
            f"Score: {patch[feature]:.2f}\n"
            f"({patch['x']}, {patch['y']})",
            color="red",
            fontsize=10
        )

        ax.axis("off")

    # 顯示 Bottom-K Patch
    for i, patch in enumerate(bottom_k):

        ax = axes[1, i]

        ax.imshow(
            patch["patch"],
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.set_title(
            f"Bottom {i + 1}\n"
            f"Score: {patch[feature]:.2f}\n"
            f"({patch['x']}, {patch['y']})",
            color="blue",
            fontsize=10
        )

        ax.axis("off")

    fig.suptitle(
        f"{feature.capitalize()} - Patch Ranking",
        fontsize=16
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.94],
        h_pad=3.0
    )

    return fig

# 繪製指定特徵的空間分布熱力圖
def plot_feature_heatmap(patches, feature, stride=config.PATCH_STRIDE):
    if len(patches) == 0:
        raise ValueError("patches must not be empty")

    if stride <= 0:
        raise ValueError("stride must be positive")

    # 計算 Patch 網格的列數與欄數
    rows = max(patch["y"] for patch in patches) // stride + 1
    cols = max(patch["x"] for patch in patches) // stride + 1

    # 建立熱力圖矩陣
    heatmap = np.full((rows, cols), np.nan, dtype=np.float64)

    # 將特徵分數填入對應的網格位置
    for patch in patches:
        row = patch["y"] // stride
        col = patch["x"] // stride

        heatmap[row, col] = patch[feature]

    # 建立繪圖區域
    fig, ax = plt.subplots(figsize=(10, 7))

    # 顯示熱力圖
    im = ax.imshow(
        heatmap,
        cmap="viridis",
        interpolation="nearest",
        origin="upper"
    )

    # 加入色階
    colorbar = fig.colorbar(im, ax=ax)

    colorbar.set_label(
        f"{feature.capitalize()} Score"
    )

    ax.set_title(
        f"{feature.capitalize()} - Feature Heatmap"
    )

    ax.set_xlabel("Patch Column")
    ax.set_ylabel("Patch Row")
    fig.tight_layout()

    return fig

# 繪製指定特徵的分數分布圖
def plot_score_distribution(patches, feature, bins=20):
    if len(patches) == 0:
        raise ValueError("patches must not be empty")

    if bins <= 0:
        raise ValueError("bins must be positive")

    # 取得所有 Patch 的特徵分數
    scores = [patch[feature] for patch in patches]

    # 計算平均值及中位數
    mean_score = np.mean(scores)
    median_score = np.median(scores)

    # 建立繪圖區域
    fig, ax = plt.subplots(figsize=(9, 6))

    # 繪製直方圖
    ax.hist(
        scores,
        bins=bins,
        color="skyblue",
        edgecolor="black",
        alpha=0.8
    )

    # 標示平均值
    ax.axvline(
        mean_score,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {mean_score:.2f}"
    )

    # 標示中位數
    ax.axvline(
        median_score,
        color="blue",
        linestyle="--",
        linewidth=2,
        label=f"Median: {median_score:.2f}"
    )

    ax.set_title(
        f"{feature.capitalize()} - Score Distribution"
    )

    ax.set_xlabel(f"{feature.capitalize()} Score")
    ax.set_ylabel("Patch Count")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    return fig

# 繪製 Heap Sort 排名分數曲線
def plot_ranking_curve(ranked, feature, k=5):
    if not 1 <= k <= len(ranked):
        raise ValueError("k must be between 1 and len(ranked)")

    # 取得排序後的特徵分數
    scores = [patch[feature] for patch in ranked]

    # 建立排名編號
    ranks = np.arange(1, len(ranked) + 1)

    # 建立繪圖區域
    fig, ax = plt.subplots(figsize=(10, 6))

    # 繪製排名曲線
    ax.plot(
        ranks,
        scores,
        color="black",
        linewidth=1.5,
        label="Heap Sort Ranking"
    )

    # 標示 Top-K 區域
    ax.axvspan(
        0.5,
        k + 0.5,
        color="red",
        alpha=0.2,
        label=f"Top-{k}"
    )

    # 標示 Bottom-K 區域
    ax.axvspan(
        len(ranked) - k + 0.5,
        len(ranked) + 0.5,
        color="blue",
        alpha=0.2,
        label=f"Bottom-{k}"
    )

    ax.set_xlim(0.5, len(ranked) + 0.5)

    ax.set_title(
        f"{feature.capitalize()} - Heap Sort Ranking Curve"
    )

    ax.set_xlabel("Rank")
    ax.set_ylabel(f"{feature.capitalize()} Score")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    return fig

# 整合所有特徵的視覺化功能
def visualize_all_features(image, patches, k=5, stride=config.PATCH_STRIDE, rankings=None):
    if not 1 <= k <= len(patches):
        raise ValueError("k must be between 1 and len(patches)")

    if stride <= 0:
        raise ValueError("stride must be positive")

    # 指定要視覺化的特徵
    feature_names = [
        "variance",
        "entropy",
        "sharpness"
    ]

    # 儲存所有 Figure
    figures = {}

    for feature in feature_names:
        if rankings is None: ranked = rank_patches(patches, feature)
        else: ranked = rankings[feature]

        # 原始影像位置標示
        figures[f"{feature}_locations"] = plot_patch_locations(image, ranked, feature, k)

        # Patch 排行榜
        figures[f"{feature}_ranking"] = plot_patch_ranking(ranked, feature, k)

        # 特徵熱力圖
        figures[f"{feature}_heatmap"] = plot_feature_heatmap(patches, feature, stride=stride)

        # 特徵分數分布圖
        figures[f"{feature}_distribution"] = plot_score_distribution(patches, feature)

        # 排名分數曲線
        figures[f"{feature}_curve"] = plot_ranking_curve(ranked, feature, k)

    return figures

# 繪製三種特徵的平均排名執行時間
def plot_execution_time(summary):
    feature_names = list(summary.keys())

    # 將秒轉換成毫秒
    mean_times = [
        summary[feature]["mean_execution_time"] * 1000
        for feature in feature_names
    ]

    std_times = [
        summary[feature]["std_execution_time"] * 1000
        for feature in feature_names
    ]

    labels = [
        feature.capitalize()
        for feature in feature_names
    ]

    # 建立繪圖區域
    fig, ax = plt.subplots(figsize=(9, 6))

    # 繪製長條圖
    bars = ax.bar(
        labels,
        mean_times,
        yerr=std_times,
        capsize=5,
        color=["steelblue", "seagreen", "orange"],
        alpha=0.8
    )

    # 標示平均執行時間
    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=3
    )

    ax.set_title(
        "Heap Sort - Average Ranking Execution Time"
    )

    ax.set_xlabel("Quality Feature")
    ax.set_ylabel("Execution Time (ms)")

    ax.set_ylim(
        0,
        max(
            mean + std
            for mean, std in zip(mean_times, std_times)
        ) * 1.2 + 1e-9
    )

    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    return fig

# 比較各項特徵的 Top-K 與 Bottom-K 分數
def plot_score_comparison(summary):
    feature_names = list(summary.keys())

    # 建立三個獨立的繪圖區域
    fig, axes = plt.subplots(
        1,
        len(feature_names),
        figsize=(5 * len(feature_names), 5),
        squeeze=False
    )

    labels = [
        "Top-K",
        "Overall",
        "Bottom-K"
    ]

    for index, feature in enumerate(feature_names):
        ax = axes[0, index]

        scores = [
            summary[feature]["mean_top_k_score"],
            summary[feature]["mean_score"],
            summary[feature]["mean_bottom_k_score"]
        ]

        bars = ax.bar(
            labels,
            scores,
            color=["indianred", "gray", "steelblue"],
            alpha=0.8
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3
        )

        ax.set_title(feature.capitalize())
        ax.set_ylabel("Average Score")
        ax.set_ylim(0, max(scores) * 1.2 + 1e-9)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Heap Sort - Quality Feature Score Comparison", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    return fig

# 儲存所有視覺化圖表
def save_figures(figures, output_dir, dpi=150):
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, fig in figures.items():
        output_path = output_dir / f"{name}.png"

        try:
            fig.savefig(
                output_path,
                dpi=dpi,
                bbox_inches="tight"
            )
        finally:
            plt.close(fig)
