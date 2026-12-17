import numpy as np
import time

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