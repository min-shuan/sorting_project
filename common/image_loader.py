from pathlib import Path
import cv2
import numpy as np
import random

from common import config

DATASET_DIR=config.DATASET_DIR

def get_image_paths(dataset_path):
    dataset_path=Path(dataset_path)

    if not dataset_path.is_dir():
        raise FileNotFoundError(f"資料夾不存在:{dataset_path}")

    image_types={".jpg",".jpeg",".png"}

    image_paths=sorted(
        path for path in dataset_path.rglob("*")
        if path.is_file() and path.suffix.lower() in image_types
    )

    if not image_paths:
        raise FileNotFoundError("資料夾中未存在影像")

    return image_paths

def get_grayscale(image_path):
    image_path=Path(image_path)
    #若是影像路徑只有英文 直接讀取影像並轉換成灰階
    #image = cv2.imread(str(image_path),cv2.IMREAD_GRAYSCALE)

    #若影像路徑有中文
    #讀取影像二進位資料
    image_data = np.fromfile(str(image_path), dtype=np.uint8)
    if image_data.size == 0:
        raise ValueError(f"影像檔案為空：{image_path}")
    #將二進位資料解碼為灰階影像
    image = cv2.imdecode(image_data, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"影像讀取灰階失敗:{image_path}")
    if image.ndim!=2:
        raise ValueError(f"影像維度錯誤")
    if image.dtype!=np.uint8:
        raise ValueError("影像資料型態錯誤")
    
    if image.shape not in [(321, 481), (481, 321)]:
        raise ValueError(
            f"影像尺寸錯誤：{image_path}，"
            f"實際尺寸為 {image.shape}"
        )
    return image

def sample_image_paths(image_paths,num_samples,seed):
    if num_samples<=0 or num_samples>len(image_paths):
        raise ValueError(
            f"抽樣數量錯誤：{num_samples}，"
            f"目前影像總數為{len(image_paths)}"
        )
    #固定亂數產生器
    rng=random.Random(seed)
    sample_paths=rng.sample(image_paths,num_samples)
    return sample_paths

#if __name__=="__main__":
#    image_paths=get_image_paths(DATASET_DIR)
#    print(f"影像總數：{len(image_paths)}")

#    sample_paths=sample_image_paths(
#        image_paths,num_samples=10,seed=config.RANDOM_SEED
#    )

#    print(f"抽取影像總數：{len(sample_paths)}")

#    for index,path in enumerate(sample_paths,start=1):
#        image=get_grayscale(path)
#
#        print(f"[{index}/{len(sample_paths)}]"
#              f"{path.name} |"
#              f"Shape：{image.shape} |"
#              f"dtype：{image.dtype}")
   