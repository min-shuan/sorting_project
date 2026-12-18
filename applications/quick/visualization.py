import numpy as np
import matplotlib.pyplot as plt

def plot_degradation_comparison(image,low_contrast,file_name):
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    fig.suptitle(f"Low Contrast Comparison_{file_name}")

    axes[0,0].imshow(image,cmap="gray",vmin=0,vmax=255)
    axes[0,0].set_title("Original Image")
    axes[0,0].axis("off")

    axes[0,1].imshow(low_contrast,cmap="gray",vmin=0,vmax=255)
    axes[0,1].set_title("Low Contrast Image")
    axes[0,1].axis("off")

    original_counts=np.bincount(image.ravel(),minlength=256)
    low_counts=np.bincount(low_contrast.ravel(),minlength=256)
    max_count=max(original_counts.max(),low_counts.max())

    for ax,counts,title in [
        (axes[1,0],original_counts,"Original Distribution"),
        (axes[1,1],low_counts,"Low Contrast Distribution")
    ]:
        ax.bar(np.arange(256),counts,width=1,color="gray")
        ax.set_title(title)
        ax.set_xlabel("Gray Level")
        ax.set_ylabel("Frequency")
        ax.set_xlim(0,255)
        ax.set_ylim(0,max_count*1.05)
    plt.tight_layout()
    plt.show()


def plot_percent_comparison(image, low_contrast, enhanced_results, file_name):

    # 整合原始影像與低對比影像
    images = [
        ("Original", image),
        ("Low Contrast", low_contrast)
    ]

    # 加入各組百分位數增強影像
    for (p_low, p_high), result in enhanced_results.items():
        images.append(
            (f"P{p_low}/P{p_high}", result["image"])
        )

    # 建立四列三欄的比較圖
    fig, axes = plt.subplots(4, 3, figsize=(15, 12))

    fig.suptitle(
        f"Percentile Contrast Stretching: {file_name}",
        fontsize=16
    )

    # 計算所有影像的灰階直方圖
    histograms = [
        np.bincount(img.ravel(), minlength=256)
        for title, img in images
    ]

    # 取得所有直方圖的最大頻率，統一 Y 軸範圍
    max_count = max(counts.max() for counts in histograms)

    for index, (title, img) in enumerate(images):

        # 計算影像及直方圖的排列位置
        row = (index // 3) * 2
        col = index % 3

        # 顯示灰階影像，固定灰階顯示範圍
        axes[row, col].imshow(
            img, cmap="gray", vmin=0, vmax=255
        )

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
    plt.show()