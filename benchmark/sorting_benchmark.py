"""三種排序演算法的正式效能比較：資料規模、初始順序與執行時間。"""

import csv
import random
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt

from algorithms.insertion_sort import insertion_sort
from algorithms.quick_sort import quick_sort
from algorithms.heap_sort import heap_sort
from benchmark.data_generator import generate_random_data, generate_distributions


# ===== 實驗參數：正式執行前可集中在此修改 =====
SEED = 42
DATA_SIZES = (9, 25, 49, 100, 500, 1000, 3000)
REPEATS = 7
MIN_VALUE = 0
MAX_VALUE = 255
OUTPUT_DIR = Path(f"outputs/benchmark/seed_{SEED}_")

# 三種排序函式以同一個名稱表管理，便於統一測試
ALGORITHMS = {
    "Insertion Sort": insertion_sort,
    "Quick Sort": quick_sort,
    "Heap Sort": heap_sort,
}

# 排列方式的名稱需與繪圖、CSV 欄位維持一致
DISTRIBUTION_NAMES = ("Random", "Sorted", "Reversed")
RAW_FIELDS = ("n", "distribution", "algorithm", "repeat", "data_seed", "pivot_seed", "elapsed_ms", "correct")
SUMMARY_FIELDS = ("n", "distribution", "algorithm", "repeats", "mean_ms", "median_ms", "std_ms", "all_correct")


def save_csv(path, records, fields):
    """將原始測量或彙整結果輸出成 Excel 可開啟的 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def measure_sort(sort_func, source_data, expected, pivot_seed):
    """只計算排序本身的時間；複製資料和正確性驗證不納入計時。"""
    # 每次排序都有獨立 List，避免原地排序影響下一個演算法
    working_data = source_data.copy()

    # Quick Sort 使用 random.randint 選 Pivot，固定並恢復全域狀態
    # 設定 Seed 和恢復亂數狀態都位於計時區間之外
    previous_state = random.getstate()
    try:
        random.seed(pivot_seed)
        start_ns = time.perf_counter_ns()
        returned = sort_func(working_data)
        elapsed_ns = time.perf_counter_ns() - start_ns
    finally:
        random.setstate(previous_state)

    # Insertion Sort 回傳新資料，Quick / Heap Sort 修改傳入資料
    sorted_result = working_data if returned is None else returned
    correct = list(sorted_result) == expected
    return elapsed_ns / 1_000_000, correct


def summarize(raw_records):
    """按資料規模、排列方式和演算法分組，計算統計指標。"""
    summaries = []
    for n in DATA_SIZES:
        for distribution in DISTRIBUTION_NAMES:
            for algorithm in ALGORITHMS:
                group = [r for r in raw_records
                         if r["n"] == n
                         and r["distribution"] == distribution
                         and r["algorithm"] == algorithm]
                elapsed = [r["elapsed_ms"] for r in group]
                summaries.append({
                    "n": n,
                    "distribution": distribution,
                    "algorithm": algorithm,
                    "repeats": len(group),
                    "mean_ms": statistics.mean(elapsed),
                    "median_ms": statistics.median(elapsed),
                    "std_ms": statistics.stdev(elapsed) if len(elapsed) > 1 else 0.0,
                    "all_correct": all(r["correct"] for r in group),
                })
    return summaries


def plot_benchmark(summaries):
    """依輸入順序分別畫出時間隨資料量增加的變化。"""
    figures_dir = OUTPUT_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    for distribution in DISTRIBUTION_NAMES:
        fig, ax = plt.subplots(figsize=(8, 5))
        for algorithm in ALGORITHMS:
            rows = [r for r in summaries
                    if r["distribution"] == distribution
                    and r["algorithm"] == algorithm]
            # 使用中位數降低單次系統排程抖動的影響
            ax.plot([r["n"] for r in rows],
                    [r["median_ms"] for r in rows],
                    marker="o", label=algorithm)

        # 不同資料規模與速度可能差數個數量級，採對數座標方便比較
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of elements (n)")
        ax.set_ylabel("Median sorting time (ms)")
        ax.set_title(f"Sorting Benchmark: {distribution}")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / f"time_vs_size_{distribution.lower()}.png", dpi=300)
        plt.close(fig)


def main():
    """執行三種排序在多種資料規模與輸入分布下的重複測試。"""
    if REPEATS < 2:
        raise ValueError("REPEATS 至少為 2，才能觀察執行時間變異")

    raw_records = []
    total = len(DATA_SIZES) * len(DISTRIBUTION_NAMES) * len(ALGORITHMS) * REPEATS
    finished = 0

    for n in DATA_SIZES:
        for repeat in range(REPEATS):
            # 每次重複測試產生另一組隨機資料，三種演算法共用該組資料
            data_seed = SEED + n * 100 + repeat
            generated = generate_random_data(
                n, min_value=MIN_VALUE, max_value=MAX_VALUE, seed=data_seed
            )
            base_data = list(generated)

            # 三種輸入順序保留相同的元素集合，只改變排列順序
            random_data, sorted_data, reversed_data = generate_distributions(base_data)
            distributions = {
                "Random": list(random_data),
                "Sorted": list(sorted_data),
                "Reversed": list(reversed_data),
            }

            for distribution, data in distributions.items():
                expected = sorted(data)
                pivot_seed = SEED + n * 1000 + repeat
                for algorithm_name, sort_func in ALGORITHMS.items():
                    elapsed_ms, correct = measure_sort(sort_func, data, expected, pivot_seed)
                    raw_records.append({
                        "n": n,
                        "distribution": distribution,
                        "algorithm": algorithm_name,
                        "repeat": repeat + 1,
                        "data_seed": data_seed,
                        "pivot_seed": pivot_seed,
                        "elapsed_ms": elapsed_ms,
                        "correct": correct,
                    })
                    finished += 1
                    if not correct:
                        # 錯誤結果不能參與效能解讀，立即停止並保留紀錄
                        save_csv(OUTPUT_DIR / "raw_partial.csv", raw_records, RAW_FIELDS)
                        raise AssertionError(
                            f"排序錯誤：{algorithm_name}, n={n}, {distribution}, repeat={repeat+1}"
                        )
                    print(f"[{finished:>3}/{total}] n={n:<4} {distribution:<8} "
                          f"{algorithm_name:<14} {elapsed_ms:>9.5f} ms", flush=True)

        # 每完成一種資料量便儲存一次，減少中途停止時的資料損失
        save_csv(OUTPUT_DIR / "raw_partial.csv", raw_records, RAW_FIELDS)

    # 輸出原始數據、統計摘要及不同輸入分布的比較曲線
    save_csv(OUTPUT_DIR / "raw_results.csv", raw_records, RAW_FIELDS)
    summaries = summarize(raw_records)
    save_csv(OUTPUT_DIR / "summary.csv", summaries, SUMMARY_FIELDS)
    plot_benchmark(summaries)

    print("\n===== Benchmark 完成 =====")
    print(f"總測試次數：{len(raw_records)}")
    print(f"排序正確：{all(r['correct'] for r in raw_records)}")
    print(f"輸出資料夾：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
