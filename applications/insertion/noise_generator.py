"""椒鹽雜訊生成模組。

接收二維灰階影像，依指定比例隨機選取不重複的位置，
將選中像素分別設定為 0（Pepper）與 255（Salt）。
"""

import numpy as np


def add_salt_pepper_noise(image, noise_ratio=0.05, seed=42):
    """為 8-bit 二維灰階影像加入椒鹽雜訊。

    參數：
        image：二維 NumPy 灰階影像（uint8）
        noise_ratio：選取注入雜訊的像素比例，範圍為 0～1
        seed：亂數種子，用於重現相同雜訊分布

    回傳：
        noisy_image：加入椒鹽雜訊後的影像副本
    """
    # 檢查輸入影像是否符合專案採用的灰階格式
    if not isinstance(image, np.ndarray) or image.ndim != 2:
        raise ValueError("image 必須是二維 NumPy 陣列")
    if image.size == 0 or image.dtype != np.uint8:
        raise ValueError("image 必須是非空的 uint8 灰階影像")

    # 驗證雜訊比例，避免負數、超過 1 或非有限數值
    if not np.isscalar(noise_ratio) or not np.isrealobj(noise_ratio):
        raise ValueError("noise_ratio 必須是 0 到 1 之間的有限數值")
    if not np.isfinite(noise_ratio) or not 0 <= noise_ratio <= 1:
        raise ValueError("noise_ratio 必須是 0 到 1 之間的有限數值")

    # 保留原始影像，並建立獨立亂數產生器
    noisy_image = image.copy()
    rng = np.random.default_rng(seed)

    # 根據選取比例計算雜訊像素數量
    total_pixels = noisy_image.size
    num_noise_pixels = int(total_pixels * noise_ratio)

    # 不重複抽取一維像素位置
    positions = rng.choice(total_pixels, size=num_noise_pixels, replace=False)

    # 將選中位置分成椒粒與鹽粒兩組，數量最多相差一個
    half = len(positions) // 2
    pepper_positions = positions[:half]
    salt_positions = positions[half:]

    # 使用 flat 以一維索引修改二維影像的像素
    noisy_image.flat[pepper_positions] = 0
    noisy_image.flat[salt_positions] = 255

    return noisy_image


def main():
    """使用固定灰階影像，檢查雜訊數量與亂數可重現性。"""
    # 測試影像原始像素全部為 128，方便精確計數
    image = np.full((10, 10), 128, dtype=np.uint8)
    noisy_image = add_salt_pepper_noise(image, noise_ratio=0.20, seed=42)

    # 比較原始與加入雜訊後的像素值
    print("原始影像：")
    print(image)
    print("加入椒鹽雜訊後：")
    print(noisy_image)

    # 20% 的 100 個像素中，黑點與白點應各有 10 個
    assert np.count_nonzero(noisy_image == 0) == 10, "Pepper 數量不正確"
    assert np.count_nonzero(noisy_image == 255) == 10, "Salt 數量不正確"
    assert np.all(image == 128), "原始影像不應被修改"

    # 相同亂數種子與輸入應產生相同結果
    repeated = add_salt_pepper_noise(image, noise_ratio=0.20, seed=42)
    assert np.array_equal(noisy_image, repeated), "相同種子的結果不一致"
    print("所有測試通過！")


if __name__ == "__main__":
    main()
