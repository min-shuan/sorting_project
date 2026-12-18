"""

特徵計算

"""

import numpy as np
import cv2

# 計算 Patch 的像素亮度變異數
def calculate_variance(patch):
    return float(np.var(patch, dtype=np.float64))

# 計算 Patch 的灰階資訊熵
def calculate_entropy(patch):
    # 統計每種灰階值出現的次數
    histogram = np.bincount(patch.ravel(), minlength=256)

    # 計算每種灰階值出現的機率
    probabilities = histogram / patch.size     
    
    # 排除機率為 0 的灰階值
    probabilities = probabilities[probabilities > 0]
    
    # 計算資訊熵
    entropy = -np.sum(probabilities * np.log2(probabilities))

    return float(entropy)

# 使用 Laplacian Variance 計算 Patch 清晰度
def calculate_sharpness(patch):
    laplacian = cv2.Laplacian(patch, cv2.CV_64F, ksize=1)
    
    sharpness = np.var(laplacian)

    return float(sharpness)

# 提取單一 Patch 的三種品質特徵
def extract_quality_features(patch):
    return {
        "variance": calculate_variance(patch),
        "entropy": calculate_entropy(patch),
        "sharpness": calculate_sharpness(patch)
    }