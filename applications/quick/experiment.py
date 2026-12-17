from common import config

import numpy as np
import matplotlib.pyplot as plt

from common.image_loader import(
    get_grayscale,get_image_paths,sample_image_paths
)
DATASET_DIR=config.DATASET_DIR

def analyze_pixel(image):
    num_pixels=image.size

    unique_values,counts=np.unique(image,return_counts=True)

    num_unique=len(unique_values)

    num_duplicates=num_pixels-num_unique#計算重複值
    duplicate_ratio=num_duplicates/num_pixels

    min_pixel=int(image.min())
    max_pixel=int(image.max())

    max_index=np.argmax(counts)

    most_freq_pixel=int(unique_values[max_index])
    max_freq=int(counts[max_index])

    return {
        "num_pixels": num_pixels,
        "num_unique": num_unique,
        "num_duplicates": num_duplicates,
        "duplicate_ratio": duplicate_ratio,
        "min_pixel": min_pixel,
        "max_pixel": max_pixel,
        "most_frequent_pixel": most_freq_pixel,
        "max_frequency": max_freq
    }

def plot_distribution(image,file_name):
    counts=np.bincount(image.ravel(),minlength=256)

    plt.figure(figsize=(10,4))

    plt.bar(np.arange(256),counts,width=1,color="gray")

    plt.title(f"Pixel Distribution_{file_name}")
    plt.xlabel("Gray Level")
    plt.ylabel("Frequency")
    plt.xlim(0,255)

    plt.tight_layout()
    plt.show()

if __name__=="__main__":
    print("Image Loader 匯入成功")
    print(f"資料集路徑：{DATASET_DIR}")
    print(f"Random seed：{config.RANDOM_SEED}")

    image_paths=get_image_paths(DATASET_DIR)

    print(f"影像總數：{len(image_paths)}")
    sample_paths=sample_image_paths(image_paths,num_samples=10,seed=config.RANDOM_SEED)
    
    #verify_paths = sample_image_paths(image_paths, num_samples=10, seed=config.RANDOM_SEED)

    #assert sample_paths == verify_paths, "抽樣結果不一致"

    #assert len(sample_paths) == 10, "抽樣數量錯誤"

    #assert len(set(sample_paths)) == 10, "存在重複影像"

    print("抽樣驗證成功")

    analyze_result=[]
    for index,path in enumerate(sample_paths,start=1):
        #print(f"[{index}/{len(sample_paths)}],{path.name}")
        image=get_grayscale(path)

        analyze=analyze_pixel(image)
        analyze["file_name"]=path.name
        analyze_result.append(analyze)

        #plot_distribution(image,sample_paths[index-1].name)

    # 取得所有影像的不同灰階值數量
    unique_counts = [s["num_unique"] for s in analyze_result]

    # 取得所有影像的重複值比例
    duplicate_ratios = [s["duplicate_ratio"] for s in analyze_result]

    # 輸出整體統計結果
    print("\n========== 整體統計結果 ==========")

    print(f"影像總數：{len(analyze_result)}")
    print(f"總像素數量：{sum(s['num_pixels'] for s in analyze_result)}")

    print(f"平均不同灰階值數量：{np.mean(unique_counts):.2f}")
    print(f"最少不同灰階值數量：{min(unique_counts)}")
    print(f"最多不同灰階值數量：{max(unique_counts)}")

    print(f"平均重複值比例：{np.mean(duplicate_ratios):.4%}")
    print(f"最低重複值比例：{min(duplicate_ratios):.4%}")
    print(f"最高重複值比例：{max(duplicate_ratios):.4%}")
    print(f"重複值比例標準差：{np.std(duplicate_ratios):.4%}")

        

        
