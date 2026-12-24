"""Insertion Sort 中值濾波實驗的影像對照圖與統計圖表。"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def _save_figure(fig, save_path):
    """建立輸出資料夾、儲存圖片並釋放繪圖資源。"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_denoising_comparison(original, noisy, filtered_by_kernel, noise_ratio, save_path):
    """每張圖展示同一張影像在相同雜訊下，不同視窗大小的結果。"""
    kernels = sorted(filtered_by_kernel)
    images = [original, noisy] + [filtered_by_kernel[k] for k in kernels]
    titles = ["Original", f"Noisy ({noise_ratio:.0%})"] + [f"Median {k}x{k}" for k in kernels]

    # 根據視窗數量動態建立一列的影像比較圖
    fig, axes = plt.subplots(1, len(images), figsize=(3.4 * len(images), 3.2))
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    _save_figure(fig, save_path)


def plot_summary_charts(summary_rows, noise_ratios, kernel_sizes, figure_dir):
    """產出品質、執行時間趨勢，以及 PSNR 改善量熱圖。"""
    figure_dir = Path(figure_dir)
    lookup = {(r["noise_ratio"], r["kernel_size"]): r for r in summary_rows}
    densities = np.array(noise_ratios) * 100

    # 圖一：不同雜訊密度與視窗大小的平均 PSNR
    fig, ax = plt.subplots(figsize=(8, 5))
    for kernel in kernel_sizes:
        values = [lookup[(ratio, kernel)]["mean_psnr_filtered"] for ratio in noise_ratios]
        ax.plot(densities, values, marker="o", label=f"{kernel}x{kernel}")
    ax.set(xlabel="Salt-and-pepper noise (%)", ylabel="Mean PSNR (dB)",
           title="Denoising quality vs. noise density")
    ax.grid(alpha=0.25)
    ax.legend(title="Kernel")
    fig.tight_layout()
    _save_figure(fig, figure_dir / "psnr_vs_noise.png")

    # 圖二：各視窗大小的平均整張影像濾波時間
    fig, ax = plt.subplots(figsize=(8, 5))
    for ratio in noise_ratios:
        values = [lookup[(ratio, kernel)]["mean_execution_time_s"] for kernel in kernel_sizes]
        ax.plot(kernel_sizes, values, marker="o", label=f"{ratio:.0%} noise")
    ax.set(xlabel="Kernel size", ylabel="Mean processing time (s)",
           title="Processing time vs. kernel size")
    ax.set_xticks(kernel_sizes)
    ax.grid(alpha=0.25)
    ax.legend(title="Noise ratio")
    fig.tight_layout()
    _save_figure(fig, figure_dir / "runtime_vs_kernel.png")

    # 圖三：PSNR 改善量熱圖，顯示「濾波後 PSNR 減去雜訊 PSNR」
    matrix = np.array([
        [lookup[(ratio, kernel)]["mean_psnr_gain_db"] for kernel in kernel_sizes]
        for ratio in noise_ratios
    ])
    fig, ax = plt.subplots(figsize=(7, 4.8))
    im = ax.imshow(matrix, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(kernel_sizes)), labels=[f"{k}x{k}" for k in kernel_sizes])
    ax.set_yticks(range(len(noise_ratios)), labels=[f"{ratio:.0%}" for ratio in noise_ratios])
    ax.set(xlabel="Kernel size", ylabel="Noise density", title="Mean PSNR gain (dB)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    color="white" if matrix[i, j] < (matrix.min() + matrix.max()) / 2 else "black")
    fig.colorbar(im, ax=ax, label="PSNR gain (dB)")
    fig.tight_layout()
    _save_figure(fig, figure_dir / "psnr_gain_heatmap.png")


def plot_ssim_chart(summary_rows, noise_ratios, kernel_sizes, figure_dir):
    """呈現各雜訊密度與視窗大小對平均 SSIM 的影響。"""
    figure_dir = Path(figure_dir)
    lookup = {(r["noise_ratio"], r["kernel_size"]): r for r in summary_rows}
    densities = np.array(noise_ratios) * 100

    # 使用與 PSNR 圖相同的 x 軸和曲線分組，便於跨指標比較
    fig, ax = plt.subplots(figsize=(8, 5))
    for kernel in kernel_sizes:
        values = [lookup[(ratio, kernel)]["mean_ssim_filtered"] for ratio in noise_ratios]
        ax.plot(densities, values, marker="o", label=f"{kernel}x{kernel}")
    ax.set(xlabel="Salt-and-pepper noise (%)", ylabel="Mean SSIM",
           title="Structural similarity vs. noise density")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(title="Kernel")
    fig.tight_layout()
    _save_figure(fig, figure_dir / "ssim_vs_noise.png")
