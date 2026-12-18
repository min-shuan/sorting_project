import numpy as np
import matplotlib.pyplot as plt

def plot_percent_comparison(image, low_contrast, enhanced_results, file_name,save_path=None):
    images = [("Original", image), ("Low Contrast", low_contrast)]

    for (p_low, p_high), result in enhanced_results.items():
        images.append((f"P{p_low}/P{p_high}", result["image"]))

    fig, axes = plt.subplots(4, 3, figsize=(15, 12))

    fig.suptitle(f"Percentile Contrast Stretching: {file_name}")

    histograms = [
        np.bincount(img.ravel(), minlength=256)
        for title, img in images
    ]

    max_count = max(counts.max() for counts in histograms)

    for index, (title, img) in enumerate(images):
        # 直方圖的排列位置
        row = (index // 3) * 2
        col = index % 3

        # 顯示灰階影像，固定灰階顯示範圍
        axes[row, col].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[row, col].set_title(title)
        axes[row, col].axis("off")

        # 繪製對應的灰階直方圖
        axes[row + 1, col].bar(
            np.arange(256),
            histograms[index],
            width=1,
            color="gray"
        )

        # 統一直方圖座標範圍
        axes[row + 1, col].set_xlim(0, 255)
        axes[row + 1, col].set_ylim(0, max_count * 1.05)

        axes[row + 1, col].set_xlabel("Gray Level")
        axes[row + 1, col].set_ylabel("Frequency")

    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.0)
    #plt.show()

    if save_path is not None:
        fig.savefig(save_path, dpi=200,bbox_inches="tight")
        print(f"圖表儲存成功：{save_path.name}")