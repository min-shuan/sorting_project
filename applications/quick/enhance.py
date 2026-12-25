from algorithms.quick_sort import quick_sort,quick_sort_fixed,quick_sort_two_way,quick_sort_two_way_random
import math
import numpy as np

from common.metrics import execution_time

def sort_pixels(image):
    pixels=image.ravel().tolist()
    quick_sort(pixels)
    return pixels


def calculate_percent(sorted_pixels,percent):
    n=len(sorted_pixels)

    if n==0:
        raise ValueError("像素資料不可為空")
    if not (0<=percent<=100):
        raise ValueError(f"百分位數需介於0~100")

    index=(percent/100)*(n-1)
    lower_index=math.floor(index)
    upper_index=math.ceil(index)

    lower_value=sorted_pixels[lower_index]
    upper_value=sorted_pixels[upper_index]

    weight=index-lower_index#內插權重=>下界需靠近上界多少距離
    result=lower_value+weight*(upper_value-lower_value)
    return result

def contrast_stretch(image,lower_bound,upper_bound):
    if upper_bound<=lower_bound:
        return image.copy()

    image_float=image.astype(np.float32)
    enhanced=(image_float-lower_bound)/(upper_bound-lower_bound)*255.0
    enhanced=np.clip(enhanced,0,255)

    enhanced=np.rint(enhanced).astype(np.uint8)#取最接近的整數，正中間時選擇偶數
    return enhanced

#測試用
SORT_METHODS = {
    "Two-way Fixed": quick_sort_two_way,
    "Two-way Random": quick_sort_two_way_random,
    "Three-way Fixed": quick_sort_fixed,
    "Three-way Random": quick_sort
}
def sort_pixels(image, sort_func=quick_sort):
    pixels = image.ravel().tolist()
    sort_func(pixels)
    return pixels

def measure_pixel_sort(image, sort_func=quick_sort):
    pixels = image.ravel().tolist()
    elapsed_time = execution_time(sort_func, pixels)
    return elapsed_time * 1000