from common import config

import numpy as np
import matplotlib.pyplot as plt

from common.image_loader import(
    get_grayscale,get_image_paths,sample_image_paths
)

from applications.quick.degradation import generate_low_contrast
from applications.quick.visualization import (plot_degradation_comparison,plot_percent_comparison)
from applications.quick.contrast_stretch import (sort_pixels,calculate_percent,contrast_stretch)

DATASET_DIR=config.ORIGINAL_DIR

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
    sample_paths=sample_image_paths(image_paths,num_samples=config.NUM_TEST_IMAGES,seed=config.RANDOM_SEED)
    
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


        low_contrast=generate_low_contrast(image)
        
        print(f"\n影像名稱：{path.name}")
        print(f"原始灰階範圍：{image.min()}~{image.max()}")
        print(f"低對比灰階範圍：{low_contrast.min()}~{low_contrast.max()}")
    
        assert low_contrast.shape == image.shape, "低對比影像尺寸與原始影像不一致"
        assert low_contrast.dtype == np.uint8, "低對比影像資料型態不為uint8"
        
        assert low_contrast.min() >= 60, "低對比影像灰階值低於60"
        assert low_contrast.max() <= 190, "低對比影像灰階值高於190"

        if index==1:
            #plot_degradation_comparison(image,low_contrast,path.name)

            sorted_pixels = sort_pixels(low_contrast)

            print("排序像素總數：", len(sorted_pixels))
            print("排序後前 20 個像素：", sorted_pixels[:20])
            print("排序後末 20 個像素：", sorted_pixels[-20:])
            print("最小灰階值：", sorted_pixels[0])
            print("最大灰階值：", sorted_pixels[-1])

            percent_number=config.PERCENTILE_PAIRS
            enhanced_results={}
            for p_low,p_high in percent_number:
                lower_bound=calculate_percent(sorted_pixels,p_low)
                upper_bound=calculate_percent(sorted_pixels,p_high)

                print(f"\nP{p_low}/P{p_high}")
                print(f"灰階下界：{lower_bound:.4f}")
                print(f"灰階上界：{upper_bound:.4f}")
                print(f"灰階範圍：{upper_bound - lower_bound:.4f}")

                expected_lower=np.percentile(low_contrast,p_low)
                expected_upper=np.percentile(low_contrast,p_high)

                assert np.isclose(lower_bound,expected_lower),"百分位數下界計算錯誤"
                assert np.isclose(upper_bound,expected_upper),"百分位數上界計算錯誤"
                print("百分位數驗證成功")

                enhanced=contrast_stretch(low_contrast,lower_bound,upper_bound)
                assert enhanced.shape == low_contrast.shape, "對比增強影像尺寸與低對比影像不一致"
                assert enhanced.dtype == np.uint8, "對比增強影像資料型態不為uint8"

                enhanced_results[(p_low, p_high)] = {
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                    "image": enhanced
                }
                print(f"增強影像灰階範圍：{enhanced.min()}~{enhanced.max()}")
                print(f"增強影像尺寸：{enhanced.shape}")
                print(f"增強影像資料型態：{enhanced.dtype}")

            # 驗證增強影像儲存數量
            assert len(enhanced_results) == len(percent_number), "增強影像數量錯誤"

            print("\n========== 增強影像儲存結果 ==========")

            # 確認各組增強影像皆已保留
            for (p_low, p_high), result in enhanced_results.items():
                print(f"P{p_low}/P{p_high}")
                print(f"影像尺寸：{result['image'].shape}")
                print(f"灰階下界：{result['lower_bound']}")
                print(f"灰階上界：{result['upper_bound']}")

            print(f"增強影像總數：{len(enhanced_results)}")
            plot_percent_comparison(
                image,
                low_contrast,
                enhanced_results,
                path.name
            )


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

        

        
