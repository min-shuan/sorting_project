"""一次完成 BSDS500 隨機抽樣、雜訊/視窗矩陣、統計、CSV 與繪圖。"""

import csv
from datetime import datetime
import statistics
import time
from pathlib import Path

from common import metrics
from common.image_loader import get_grayscale, get_image_paths, sample_image_paths
from applications.insertion.median_filter import median_filter
from applications.insertion.noise_generator import add_salt_pepper_noise
from applications.insertion.visualization import (
    plot_denoising_comparison,
    plot_summary_charts,
    plot_ssim_chart,
)

# ===== 可調整的實驗設定 =====
DATASET_DIR = Path("datasets/images/train")
OUTPUT_ROOT = Path("outputs/insertion/inplace_multi_seed")
NUM_SAMPLES = 30
SAMPLE_SEEDS = (42, 123, 2026)
NOISE_RATIOS = (0.05, 0.10, 0.20, 0.30)
KERNEL_SIZES = (3, 5, 7)
EXAMPLE_IMAGES = 3  # 只為抽中影像的前 3 張產生影像對照圖，控制輸出檔案量

RESULT_FIELDS = [
    "image_id", "source_path", "noise_seed", "noise_ratio", "kernel_size",
    "mse_noisy", "mse_filtered", "psnr_noisy", "psnr_filtered",
    "ssim_noisy", "ssim_filtered", "ssim_gain",
    "psnr_gain_db", "mse_reduction_pct", "execution_time_s",
]
SUMMARY_FIELDS = [
    "noise_ratio", "kernel_size", "num_images", "mean_mse_noisy",
    "mean_mse_filtered", "mean_psnr_noisy", "mean_psnr_filtered",
    "mean_psnr_gain_db", "std_psnr_gain_db",
    "mean_ssim_noisy", "mean_ssim_filtered", "mean_ssim_gain", "std_ssim_gain",
    "num_ssim_improved", "mean_mse_reduction_pct",
    "mean_execution_time_s", "std_execution_time_s", "num_improved",
]


def save_csv(path, rows, fieldnames):
    """以 Excel 可正常辨識的 UTF-8 編碼儲存結果。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean(rows, field):
    """取得特定欄位的算術平均。"""
    return statistics.mean(row[field] for row in rows)


def sample_std(rows, field):
    """以樣本標準差描述影像間的變異，只有一筆時回傳零。"""
    values = [row[field] for row in rows]
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summarize(result_rows):
    """依雜訊比例與視窗大小分組，彙整相同實驗條件下的影像表現。"""
    summaries = []
    for noise_ratio in NOISE_RATIOS:
        for kernel in KERNEL_SIZES:
            group = [r for r in result_rows if r["noise_ratio"] == noise_ratio
                     and r["kernel_size"] == kernel]
            summaries.append({
                "noise_ratio": noise_ratio,
                "kernel_size": kernel,
                "num_images": len(group),
                "mean_mse_noisy": mean(group, "mse_noisy"),
                "mean_mse_filtered": mean(group, "mse_filtered"),
                "mean_psnr_noisy": mean(group, "psnr_noisy"),
                "mean_psnr_filtered": mean(group, "psnr_filtered"),
                "mean_psnr_gain_db": mean(group, "psnr_gain_db"),
                "std_psnr_gain_db": sample_std(group, "psnr_gain_db"),
                "mean_ssim_noisy": mean(group, "ssim_noisy"),
                "mean_ssim_filtered": mean(group, "ssim_filtered"),
                "mean_ssim_gain": mean(group, "ssim_gain"),
                "std_ssim_gain": sample_std(group, "ssim_gain"),
                "num_ssim_improved": sum(r["ssim_gain"] > 0 for r in group),
                "mean_mse_reduction_pct": mean(group, "mse_reduction_pct"),
                "mean_execution_time_s": mean(group, "execution_time_s"),
                "std_execution_time_s": sample_std(group, "execution_time_s"),
                "num_improved": sum(r["psnr_gain_db"] > 0 for r in group),
            })
    return summaries


def run_seed(image_paths, seed, output_dir):
    """保留原本抽樣與雜訊規則，每組種子獨立儲存。"""
    selected = sample_image_paths(image_paths, num_samples=NUM_SAMPLES, seed=seed)

    # 紀錄被抽到的原始路徑，避免事後無法重現抽樣結果
    manifest = [{"sample_index": i, "image_id": path.stem, "source_path": str(path)}
                for i, path in enumerate(selected, start=1)]
    save_csv(output_dir / "sample_manifest.csv", manifest,
             ["sample_index", "image_id", "source_path"])

    results = []
    total = len(selected) * len(NOISE_RATIOS) * len(KERNEL_SIZES)
    finished = 0

    # 對每張影像逐一施加所有雜訊比例，再測試全部濾波視窗
    for image_index, image_path in enumerate(selected, start=1):
        original = get_grayscale(image_path)
        image_id = image_path.stem
        noise_seed = seed + image_index

        for noise_ratio in NOISE_RATIOS:
            # 同一張影像、同一雜訊比例下，所有視窗共用完全相同的雜訊影像
            noisy = add_salt_pepper_noise(original, noise_ratio=noise_ratio,
                                         seed=noise_seed)
            mse_noisy = float(metrics.calculate_mse(original, noisy))
            psnr_noisy = float(metrics.calculate_psnr(original, noisy))
            # 只需為每張含雜訊影像計算一次 SSIM，三種視窗共用
            ssim_noisy = float(metrics.calculate_ssim(original, noisy))
            filtered_by_kernel = {}

            for kernel in KERNEL_SIZES:
                # 計時區間只包含完整中值濾波流程，不含讀檔、評估或繪圖
                start = time.perf_counter()
                filtered = median_filter(noisy, kernel_size=kernel)
                elapsed = time.perf_counter() - start

                mse_filtered = float(metrics.calculate_mse(original, filtered))
                psnr_filtered = float(metrics.calculate_psnr(original, filtered))
                ssim_filtered = float(metrics.calculate_ssim(original, filtered))

                results.append({
                    "image_id": image_id,
                    "source_path": str(image_path),
                    "noise_seed": noise_seed,
                    "noise_ratio": noise_ratio,
                    "kernel_size": kernel,
                    "mse_noisy": mse_noisy,
                    "mse_filtered": mse_filtered,
                    "psnr_noisy": psnr_noisy,
                    "psnr_filtered": psnr_filtered,
                    "ssim_noisy": ssim_noisy,
                    "ssim_filtered": ssim_filtered,
                    "ssim_gain": ssim_filtered - ssim_noisy,
                    "psnr_gain_db": psnr_filtered - psnr_noisy,
                    "mse_reduction_pct": (1 - mse_filtered / mse_noisy) * 100
                    if mse_noisy > 0 else 0.0,
                    "execution_time_s": elapsed,
                })

                # 只有示例影像需要保留各視窗的完整濾波結果以便製圖
                if image_index <= EXAMPLE_IMAGES:
                    filtered_by_kernel[kernel] = filtered

                finished += 1
                print(f"[seed={seed}] [{finished:>3}/{total}] {image_id} | "
                      f"noise={noise_ratio:.0%}, kernel={kernel}x{kernel} | "
                      f"PSNR={psnr_filtered:.2f} dB | "
                      f"SSIM={ssim_filtered:.4f} | {elapsed:.3f}s", flush=True)

            # 同一組雜訊濃度下，將不同視窗結果排在同一張圖上比較
            if image_index <= EXAMPLE_IMAGES:
                plot_denoising_comparison(
                    original, noisy, filtered_by_kernel, noise_ratio,
                    output_dir / "figures" / "examples" /
                    f"{image_id}_noise_{round(noise_ratio * 100):02d}.png",
                )

        # 每張影像結束就暫存結果，途中中斷時仍能保留已完成的資料
        save_csv(output_dir / "results_partial.csv", results, RESULT_FIELDS)

    # 所有條件完成後產生逐張結果、彙整統計與三張摘要圖表
    save_csv(output_dir / "results.csv", results, RESULT_FIELDS)
    save_summary(results, output_dir)
    return results


def save_summary(results, output_dir):
    """同一套統計與繪圖函式用於各組和合併結果。"""
    summary_rows = summarize(results)
    save_csv(output_dir / "summary.csv", summary_rows, SUMMARY_FIELDS)
    plot_summary_charts(summary_rows, NOISE_RATIOS, KERNEL_SIZES,
                        output_dir / "figures" / "summary")
    plot_ssim_chart(summary_rows, NOISE_RATIOS, KERNEL_SIZES,
                    output_dir / "figures" / "summary")

    print("\n===== Experiment Summary =====")
    for row in summary_rows:
        print(f"noise={row['noise_ratio']:.0%} | "
              f"kernel={row['kernel_size']}x{row['kernel_size']} | "
              f"PSNR gain={row['mean_psnr_gain_db']:.2f} "
              f"± {row['std_psnr_gain_db']:.2f} dB | "
              f"SSIM={row['mean_ssim_filtered']:.4f} "
              f"(gain={row['mean_ssim_gain']:+.4f}) | "
              f"mean time={row['mean_execution_time_s']:.3f}s | "
              f"improved={row['num_improved']}/{row['num_images']}")
    print(f"\n輸出位置：{output_dir}")


def main():
    """一次執行三組種子，每次建立新目錄，避免覆蓋歷史結果。"""
    image_paths = get_image_paths(DATASET_DIR)
    if len(image_paths) < NUM_SAMPLES:
        raise ValueError(f"影像只有 {len(image_paths)} 張，少於抽樣數 {NUM_SAMPLES}")
    run_dir = OUTPUT_ROOT / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"本次輸出位置：{run_dir.resolve()}", flush=True)
    combined = []
    for seed in SAMPLE_SEEDS:
        rows = run_seed(image_paths, seed, run_dir / f"seed_{seed}")
        combined.extend({"sample_seed": seed, **row} for row in rows)

    # 不同種子可能抽中相同影像。每次抽樣各保留一筆觀測。
    folder = run_dir / "combined"
    save_csv(folder / "results.csv", combined, ["sample_seed", *RESULT_FIELDS])
    save_summary(combined, folder)

    # 每個視窗的平均耗時涵蓋全部雜訊比例，倍率以 3×3 為基準。
    runtime = []
    for k in KERNEL_SIZES:
        group = [r for r in combined if r["kernel_size"] == k]
        seconds = mean(group, "execution_time_s")
        runtime.append({"kernel_size": k, "runs": len(group),
                        "mean_seconds": seconds})
    baseline = next(r["mean_seconds"] for r in runtime if r["kernel_size"] == 3)
    for row in runtime:
        row["relative_to_3x3"] = row["mean_seconds"] / baseline
    save_csv(folder / "runtime.csv", runtime,
             ["kernel_size", "runs", "mean_seconds", "relative_to_3x3"])
    print(f"完成 {len(combined)} 次濾波，共 {len({r['image_id'] for r in combined})} 張不同影像")
    print(f"合併結果：{folder.resolve()}")


if __name__ == "__main__":
    main()
