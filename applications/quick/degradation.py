import numpy as np

def generate_low_contrast(image,low=60,high=190):#低對比灰階輸出範圍
    image_float=image.astype(np.float32)
    low_contrast=low+(high-low)*(image_float/255.0)
    low_contrast=np.rint(low_contrast).astype(np.uint8)

    return low_contrast