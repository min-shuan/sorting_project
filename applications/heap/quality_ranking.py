"""

Patch 排名

"""

from algorithms.heap_sort import heap_sort

# 根據指定特徵對 Patch 進行排名
def rank_patches(patches, feature, descending=True):
    ranked_patches = patches.copy()

    heap_sort(ranked_patches, key=lambda x: (x[feature], x["y"], x["x"]))

    if descending:
        ranked_patches.reverse()

    return ranked_patches

# 取得特徵分數最高的 K 個 Patch
def get_top_k(ranked_patches, k):
    return ranked_patches[:k]

# 取得特徵分數最低的 K 個 Patch
def get_bottom_k(ranked_patches, k):
    return ranked_patches[-k:][::-1]

# 建立三種特徵的排行榜
def rank_all_features(patches):
    return {
        "variance": rank_patches(patches, "variance"),
        "entropy": rank_patches(patches, "entropy"),
        "sharpness": rank_patches(patches, "sharpness")
    }