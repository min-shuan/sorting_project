import numpy as np
import time

from skimage.metrics import structural_similarity
from collections import Counter
# ==============================
# 影像品質評估
# ==============================

def calculate_mse(original, processed):
    # 檢查兩張影像的形狀是否一致
    if original.shape != processed.shape:
        raise ValueError("兩張影像的尺寸不一致")
    if original.size == 0:
        raise ValueError("影像不得為空陣列")

    original = original.astype(np.float64)
    processed = processed.astype(np.float64)

    squared_difference = (original - processed) ** 2 # 計算兩張影像逐元素差值的平方
    mse = np.mean(squared_difference) # 計算平均值
    return mse

def calculate_psnr(original, processed, max_pixel_value=255):
    mse = calculate_mse(original, processed)
    if not np.isfinite(max_pixel_value) or max_pixel_value <= 0:
        raise ValueError("max_pixel_value 必須是有限的正數")
    if mse == 0:
        return float('inf')

    psnr = 10 * np.log10((max_pixel_value ** 2) / mse)
    return psnr

# ==============================
# 排序正確性評估
# ==============================

def check_sort_correctness(original, result):
    frequency = {}

    # 檢查排序結果是否正確
    for i in range(1, len(result)):
        if result[i] < result[i-1]:
            print("陣列排序錯誤")
            return False


    # 檢查陣列元素是否完整
    for value in original:
        if value in frequency:
            frequency[value] += 1
        else:
            frequency[value] = 1
    for value in result:
        if value in frequency:
            frequency[value] -= 1
        else:
            print("出現original未見值")
            return False
    for count in frequency.values():
        if count != 0:
            print("陣列元素完整度缺失")
            return False

    print("check_sort_correctness pass")
    return True

def execution_time(sort_func, data):
    test_data = data.copy()
    start_time = time.perf_counter()
    sort_func(test_data)
    end_time = time.perf_counter()

    return end_time - start_time

def calculate_ssim(original, processed):
    """計算兩張 8-bit 灰階影像的結構相似度（SSIM）。

    相同位置比較原始影像與處理結果；1 表示完全一致。
    使用 data_range=255，避免依影像實際亮度範圍改變評估尺度。
    """
    # 驗證影像格式、尺寸，避免誤用 RGB 圖或不同大小的陣列
    if not isinstance(original, np.ndarray) or not isinstance(processed, np.ndarray):
        raise TypeError("original 和 processed 必須是 NumPy 陣列")
    if original.ndim != 2 or processed.ndim != 2:
        raise ValueError("SSIM 僅支援二維灰階影像")
    if original.shape != processed.shape:
        raise ValueError("兩張影像的尺寸不一致")
    if min(original.shape) < 7:
        raise ValueError("SSIM 預設 7×7 視窗要求影像兩個維度至少為 7")
    if original.dtype != np.uint8 or processed.dtype != np.uint8:
        raise ValueError("此專案的 SSIM 請傳入 uint8 灰階影像")

    # 固定 8-bit 灰階的動態範圍，保持不同影像間的比較一致
    return float(structural_similarity(original, processed, data_range=255))

def calculate_rms_contrast(image):
    """
    計算灰階影像的 RMS Contrast。

    Parameters
    ----------
    image : np.ndarray
        二維灰階影像，像素範圍為 0~255。

    Returns
    -------
    float
        RMS Contrast。
    """

    # 將影像轉換成 float64 array，以避免計算過程中溢位
    image = np.asarray(image, dtype=np.float64)

    # 計算整張影像所有像素的平均亮度
    mean = np.mean(image)

    rms_contrast = np.sqrt( # 計算所有平方差的平均值，也就是根號變異數，得到的就是 RMS Contrast (均方根對比度)
        np.mean((image - mean) ** 2) # 計算所有像素與平均亮度的差距再平方
    )

    return float(rms_contrast)
    
def calculate_saturation_ratio(image):
    """
    計算灰階影像的黑色、白色及總飽和比例。

    Parameters
    ----------
    image : np.ndarray
        二維灰階影像，像素範圍為 0~255。

    Returns
    -------
    dict
        黑色、白色及總飽和比例，範圍為 0~1。
    """

    image = np.asarray(image)

    total_pixels = image.size # 取得整張影像的總像素數

    black_pixels = np.count_nonzero(image == 0) # 找到所有像素 = 0 的位置，並計算數量

    white_pixels = np.count_nonzero(image == 255) # 找到所有像素 = 255 的位置，並計算數量

    # 計算黑色與白色像素占整張影像的比例。
    black_ratio = black_pixels / total_pixels 
    white_ratio = white_pixels / total_pixels

    saturation_ratio = black_ratio + white_ratio

    return {
        "black_ratio": float(black_ratio),
        "white_ratio": float(white_ratio),
        "saturation_ratio": float(saturation_ratio)
    }

# 要安裝套件 python -m pip install scikit-image
def calculate_ssim(original, processed):
    """
    計算兩張灰階影像的結構相似度 SSIM。

    Parameters
    ----------
    original : np.ndarray
        原始灰階影像。

    processed : np.ndarray
        處理後的灰階影像。

    Returns
    -------
    float
        SSIM，越接近 1 代表越相似。
    """

    original = np.asarray(original, dtype=np.float64)

    processed = np.asarray(processed, dtype=np.float64)

    # SSIM 必須比較相同尺寸且對齊的影像，因此需要先檢查兩張影像的尺寸是否相同
    if original.shape != processed.shape:
        raise ValueError("Images must have the same shape")

    ssim_value = structural_similarity(
        original,
        processed,
        data_range=255, # 指定像素動態範圍，因為灰階影像的像素值範圍是 0~255
        channel_axis=None # 表示輸入是沒有獨立色彩通道維度的灰階影像
    )

    return float(ssim_value)

def calculate_sorting_correctness(original, ranked, key=None, reverse=False):
    """
    驗證排序結果是否正確。

    Parameters
    ----------
    original : list
        排序前的原始資料。

    ranked : list
        Heap Sort 排序後的資料。

    key : callable or None
        用於取得排序依據的函式。

    reverse : bool
        True 表示降冪排序，False 表示升冪排序。

    Returns
    -------
    bool
        True 表示排序正確，False 表示排序錯誤。
    """

    if key is None:
        key = lambda x: x

    # 使用內建排序建立參考排名
    expected = sorted(original, key=key, reverse=reverse)

    # 取得參考排名的排序分數
    expected_scores = [key(x) for x in expected]

    # 取得 Heap Sort 後的排序分數
    ranked_scores = [key(x) for x in ranked]

    # 比較參考排名分數與 Heap Sort 排名分數是否一致
    return expected_scores == ranked_scores

def calculate_element_preservation(
    original, ranked, key=None
):
    """
    驗證排序前後的元素是否完整保留。

    Parameters
    ----------
    original : list
        排序前的原始資料。

    ranked : list
        排序後的資料。

    key : callable, optional
        取得可雜湊元素識別值的函式。

    Returns
    -------
    bool
        排序前後的元素及其數量是否一致。
    """

    if key is None:
        key = lambda x: x

    original_counts = Counter(
        key(x) for x in original
    )

    ranked_counts = Counter(
        key(x) for x in ranked
    )

    return original_counts == ranked_counts