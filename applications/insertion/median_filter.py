from algorithms.insertion_sort import insertion_sort
from common import image_loader
import numpy as np

def median_filter(image, kernel_size = 3):

    filtered_image = image.copy()
    height, width = image.shape
    for y in range(1, height-1):
        for x in range(1, width-1):
            window = image[y-1:y+2, x-1:x+2] #不包含結尾索引，所以要 +2
            sorted_pixels = insertion_sort(window.flatten()) # 將視窗展開為一維再進行插入排序
            filtered_image[y, x] = sorted_pixels[len(sorted_pixels) // 2]
    return filtered_image