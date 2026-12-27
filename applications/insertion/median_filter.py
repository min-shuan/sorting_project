"""使用 Insertion Sort 實作可調整視窗大小的二維灰階中值濾波。"""

import numpy as np
from algorithms.insertion_sort import insertion_sort


def median_filter(image, kernel_size=3):
    """對 uint8 二維影像進行中值濾波，並使用 reflect 模式處理邊界。"""
    # 驗證輸入資料，避免視窗擷取時出現難以追查的例外
    if not isinstance(image, np.ndarray) or image.ndim != 2:
        raise ValueError("image 必須是二維 NumPy 陣列")
    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("image 必須是非空的 uint8 灰階影像")
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, int):
        raise ValueError("kernel_size 必須是奇數整數")
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size 必須是大於等於 3 的奇數")

    # 反射填補邊界，讓每個像素都使用相同大小的排序視窗
    radius = kernel_size // 2
    padded = np.pad(image, radius, mode="reflect")
    filtered = np.empty_like(image)
    height, width = image.shape

    # 逐像素取出視窗，透過自行實作的 Insertion Sort 取得中位數
    for y in range(height):
        for x in range(width):
            window = padded[y:y + kernel_size, x:x + kernel_size]
            sorted_pixels = insertion_sort(window.flatten())
            filtered[y, x] = sorted_pixels[len(sorted_pixels) // 2]

    return filtered
