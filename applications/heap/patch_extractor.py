"""

影像切割

"""

from common import config

def extract_patches(
        image,
        patch_size=config.PATCH_SIZE,
        stride=config.PATCH_STRIDE
):

    # 檢查是否為二維灰階影像
    if image.ndim != 2:
        raise ValueError("Image is not a 2-D grayscale image!")

    # 檢查參數是否合法
    if patch_size <= 0 or stride <= 0:
        raise ValueError("patch_size and stride must be positive!")

    # 取得影像高度與寬度
    height, width = image.shape

    # 儲存所有 Patch
    patches = []

    # 移動
    for y in range(0, height - patch_size + 1, stride):
        for x in range(0, width - patch_size + 1, stride):

            # 擷取指定範圍的 patch
            patch = image[y:y + patch_size, x:x + patch_size]

            # store patch 和其位置
            patches.append({"x":x, "y":y, "patch":patch})

    return patches