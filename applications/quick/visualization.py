import numpy as np
import matplotlib.pyplot as plt

def plot_percent_comparison(image, low_contrast, enhanced_results, file_name,save_path=None):
    #比較影像低對比及增強效果
    images = [("Original", image), ("Low Contrast", low_contrast)]
    for (p_low, p_high), result in enhanced_results.items():
        images.append((f"P{p_low}/P{p_high}", result["image"]))

    fig, axes = plt.subplots(4, 3, figsize=(15, 12))
    fig.suptitle(f"Percentile Contrast Stretching: {file_name}")

    histograms = [
        np.bincount(img.ravel(), minlength=256)#統計灰階值出現次數
        for title, img in images
    ]

    max_count = max(counts.max() for counts in histograms)

    for index, (title, img) in enumerate(images):
        row = (index // 3) * 2
        col = index % 3

        # 顯示灰階影像，固定灰階顯示範圍
        axes[row, col].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[row, col].set_title(title)
        axes[row, col].axis("off")

        # 繪製對應的灰階直方圖
        axes[row + 1, col].bar(np.arange(256), histograms[index], width=1, color="gray")

        # 統一直方圖座標範圍
        axes[row + 1, col].set_xlim(0, 255)
        axes[row + 1, col].set_ylim(0, max_count * 1.05)

        axes[row + 1, col].set_xlabel("Gray Level")
        axes[row + 1, col].set_ylabel("Frequency")

    plt.tight_layout()
    #plt.show()

    if save_path is not None:
        fig.savefig(save_path, dpi=200,bbox_inches="tight")
        print(f"圖表儲存成功：{save_path.name}")


def plot_range_comparison(image, range_results, file_name, save_dir):
    results = list(range_results.items())

    groups_per_figure = 4

    for start in range(0, len(results), groups_per_figure):

        batch = results[start : start + groups_per_figure]
        page = start // groups_per_figure + 1

        fig, axes = plt.subplots(len(batch) + 1, 4, figsize=(16, 3.5 * (len(batch) + 1)))

        fig.suptitle(f"Low Contrast Range Experiment: {file_name}")

        axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
        axes[0, 0].set_title("Original Image")
        axes[0, 0].axis("off")

        original_counts = np.bincount(image.ravel(), minlength=256)

        axes[0, 1].bar(np.arange(256), original_counts, width=1, color="gray")
        axes[0, 1].set_title("Original Histogram")
        axes[0, 1].set_xlim(0, 255)
        axes[0, 1].set_xlabel("Gray Level")
        axes[0, 1].set_ylabel("Frequency")
        axes[0, 2].axis("off")
        axes[0, 3].axis("off")

        # 依序顯示各組低對比影像及增強結果
        for row, ((low, high), result) in enumerate(batch, start=1):
            low_contrast = result["low_contrast"]
            enhanced = result["enhanced"]

            low_counts = np.bincount(low_contrast.ravel(), minlength=256)
            enhanced_counts = np.bincount(enhanced.ravel(), minlength=256)
            max_count = max(low_counts.max(), enhanced_counts.max())

            # 低對比影像
            axes[row, 0].imshow(low_contrast, cmap="gray", vmin=0, vmax=255)
            axes[row, 0].set_title(
                f"Low Contrast: {low}~{high}\n"
                f"Width: {high - low}"
            )
            axes[row, 0].axis("off")

            # 低對比影像直方圖
            axes[row, 1].bar(np.arange(256), low_counts, width=1, color="gray")
            axes[row, 1].set_title("Low Contrast Histogram")

            # 增強後影像
            axes[row, 2].imshow(enhanced, cmap="gray", vmin=0, vmax=255)
            axes[row, 2].set_title(
                f"Enhanced Image\n"
                f"Gray Levels: {len(np.unique(enhanced))}"
            )
            axes[row, 2].axis("off")

            # 增強後影像直方圖
            axes[row, 3].bar(np.arange(256), enhanced_counts, width=1, color="gray")
            axes[row, 3].set_title("Enhanced Histogram")

            # 統一灰階座標及同組頻率範圍
            for ax in [axes[row, 1], axes[row, 3]]:
                ax.set_xlim(0, 255)
                ax.set_ylim(0, max_count * 1.05)
                ax.set_xlabel("Gray Level")
                ax.set_ylabel("Frequency")

        plt.tight_layout()
        save_path = save_dir / f"{file_name}_range_{page}.png"
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

        print(f"範圍比較圖儲存成功：{save_path.name}")

def plot_quick_comparison(overall_results, save_dir):
    save_dir.mkdir(parents=True, exist_ok=True)

    algorithms = list(overall_results.keys())
    mean_times = list(overall_results.values())

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(algorithms, mean_times, color=["steelblue", "orange", "seagreen", "purple"])

    ax.bar_label(bars, fmt="%.2f ms", padding=3)

    ax.set_title("Quick Sort Average Sorting Time")
    ax.set_xlabel("Quick Sort Version")
    ax.set_ylabel("Average Sorting Time (ms)")
    ax.set_ylim(0, max(mean_times) * 1.15)

    plt.tight_layout()

    output_path = save_dir / "average_sorting_time.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"圖表儲存成功：{output_path}")