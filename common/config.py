from pathlib import Path

# 專案根目錄，避免使用個人電腦的絕對路徑
ROOT_DIR = Path(__file__).resolve().parents[1]

# ==========================
# 資料集設定
# ==========================

DATASET_DIR = ROOT_DIR / "datasets"
ORIGINAL_DIR = DATASET_DIR / "images"
MANIFEST_PATH = DATASET_DIR / "image_info.csv"

# ==========================
# 共同實驗設定
# ==========================

RANDOM_SEED = 42
NUM_TEST_IMAGES = 10
NUM_TRIALS = 10
PIXEL_MAX = 255

# ==========================
# Insertion Sort 實驗設定
# ==========================

NOISE_RATIOS = [0.05, 0.10, 0.20]
KERNEL_SIZES = [3, 5]
PADDING_MODE = "reflect"

# ==========================
# Quick Sort 實驗設定
# ==========================
LOW_CONTRAST_RANGES=[
    (60,190),
    (70,180),
    (80,170),
    (90,160),
    (100,150),
    (110,140),
    (110,135),
    (110,130),
    (110,125),
    (120,130)
]
RANGE_PERCENT_PAIR=(1,99)

QUICK_VERSION_times=5

PERCENTILE_PAIRS = [
    (1, 99),
    (5, 95),
    (10, 90),
    (15, 85)
]

# ==========================
# Heap Sort 實驗設定
# ==========================

PATCH_SIZE = 32
PATCH_STRIDE = 32

# ==========================
# 結果輸出路徑
# ==========================

OUTPUT_DIR = ROOT_DIR / "outputs"

INSERTION_OUTPUT = OUTPUT_DIR / "insertion"
QUICK_OUTPUT = OUTPUT_DIR / "quick"
HEAP_OUTPUT = OUTPUT_DIR / "heap"
BENCHMARK_OUTPUT = OUTPUT_DIR / "benchmark"