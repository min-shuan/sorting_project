from common import config

import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

from common.image_loader import(
    get_grayscale,get_image_paths,sample_image_paths
)

from applications.quick.degradation import generate_low_contrast
from applications.quick.visualization import plot_percent_comparison
from applications.quick.contrast_stretch import (sort_pixels,calculate_percent,contrast_stretch)
from common.metrics import (calculate_rms_contrast,calculate_psnr,calculate_saturation_ratio)

DATASET_DIR=config.ORIGINAL_DIR

def analyze_pixel(image):#計算灰階值大小及重複比例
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

def save_file(image,output_path):
    output_path=Path(output_path)
    success,encoded=cv2.imencode(output_path.suffix,image)
    if not success:
        raise ValueError(f"影像編碼失敗：{output_path}")
    encoded.tofile(str(output_path))

if __name__=="__main__":
    #路徑設置
    low_contrast_dir=config.QUICK_OUTPUT/"low_contrast"
    enhanced_dir=config.QUICK_OUTPUT/"enhanced"
    figures_dir=config.QUICK_OUTPUT/"figures"
    results_path=config.QUICK_OUTPUT/"results.csv"

    for output_dir in [low_contrast_dir, enhanced_dir, figures_dir]:
        output_dir.mkdir(parents=True, exist_ok=True)

    print("\n========== 輸出路徑 ==========")
    print(f"低對比影像輸出路徑：{low_contrast_dir}")
    print(f"增強影像輸出路徑：{enhanced_dir}")
    print(f"圖表輸出路徑：{figures_dir}")
    print(f"csv輸出路徑：{results_path}")

    #確認實驗設定
    print("Image Loader 匯入成功")
    print(f"資料集路徑：{DATASET_DIR}")
    print(f"Random seed：{config.RANDOM_SEED}")

    #確認影像總數
    image_paths=get_image_paths(DATASET_DIR)
    print(f"影像總數：{len(image_paths)}")

    #確認隨機採樣總數資訊
    sample_paths=sample_image_paths(image_paths,num_samples=config.NUM_TEST_IMAGES,seed=config.RANDOM_SEED)
    verify_paths = sample_image_paths(image_paths, num_samples=config.NUM_TEST_IMAGES, seed=config.RANDOM_SEED)
    assert sample_paths == verify_paths, "抽樣結果不一致"
    assert len(sample_paths) == config.NUM_TEST_IMAGES, "抽樣數量錯誤"
    assert len(set(sample_paths)) == config.NUM_TEST_IMAGES, "存在重複影像"
    print("抽樣驗證成功")

    analyze_result=[]
    enhanced_results={}

    #影像分析
    for index,path in enumerate(sample_paths,start=1):
        image=get_grayscale(path)
        original_rms=calculate_rms_contrast(image)
        original_saturation=calculate_saturation_ratio(image)

        #影像灰階值分析
        analyze=analyze_pixel(image)
        analyze["file_name"]=path.name
        analyze_result.append(analyze)

        #低對比灰階影像
        low_contrast=generate_low_contrast(image)
        low_rms=calculate_rms_contrast(low_contrast)
        low_psnr=calculate_psnr(image,low_contrast)
        low_saturation=calculate_saturation_ratio(low_contrast)

        print(f"\n影像名稱：{path.name}")
        print(f"原始灰階範圍：{image.min()}~{image.max()}")
        print(f"低對比灰階範圍：{low_contrast.min()}~{low_contrast.max()}")
    
        assert low_contrast.shape == image.shape, "低對比影像尺寸與原始影像不一致"
        assert low_contrast.dtype == np.uint8, "低對比影像資料型態不為uint8"
        assert low_contrast.min() >= 60, "低對比影像灰階值低於60"
        assert low_contrast.max() <= 190, "低對比影像灰階值高於190"

        low_contrast_output_path = low_contrast_dir / f"{path.stem}_low.png"
        save_file(low_contrast, low_contrast_output_path)
        print(f"低對比影像儲存成功：{low_contrast_output_path.name}")
        
        #像素排序
        sorted_pixels = sort_pixels(low_contrast)
        print("排序像素總數：", len(sorted_pixels))
        print("排序後前 20 個像素：", sorted_pixels[:20])
        print("排序後末 20 個像素：", sorted_pixels[-20:])
        print("最小灰階值：", sorted_pixels[0])
        print("最大灰階值：", sorted_pixels[-1])

        #百分比灰階對比拉伸增強
        percent_number=config.PERCENTILE_PAIRS
        enhanced_image={}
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
            enhanced_rms=calculate_rms_contrast(enhanced)
            enhanced_psnr=calculate_psnr(image,enhanced)
            enhanced_saturation=calculate_saturation_ratio(enhanced)

            assert enhanced.shape == low_contrast.shape, "對比增強影像尺寸與低對比影像不一致"
            assert enhanced.dtype == np.uint8, "對比增強影像資料型態不為uint8"

            enhanced_output_path= enhanced_dir / f"{path.stem}_enhanced_P{p_low}_P{p_high}.png"
            save_file(enhanced, enhanced_output_path)
            print(f"增強影像儲存成功：{enhanced_output_path.name}")      

            enhanced_image[(p_low, p_high)] = {
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "image": enhanced
            }
            print(f"增強影像灰階範圍：{enhanced.min()}~{enhanced.max()}")
            print(f"增強影像尺寸：{enhanced.shape}")
            print(f"增強影像資料型態：{enhanced.dtype}")
            
        enhanced_results[path.name] = enhanced_image
        assert len(enhanced_image) == len(percent_number), "增強影像數量錯誤"

        print("\n========== 增強影像儲存結果 ==========")
        for (p_low, p_high), result in enhanced_image.items():
            print(f"P{p_low}/P{p_high}")
            print(f"影像尺寸：{result['image'].shape}")
            print(f"灰階下界：{result['lower_bound']}")
            print(f"灰階上界：{result['upper_bound']}")

        print(f"增強影像總數：{len(enhanced_image)}")

        #增強後灰階直方圖
        figure_output_path = figures_dir / f"{path.stem}_comparison.png"
        plot_percent_comparison(
            image,
            low_contrast,
            enhanced_image,
            path.name,
            save_path=figure_output_path
        )
    assert len(enhanced_results) == len(sample_paths), "批次影像數量錯誤"

    #驗證結果是否符合預期
    for file_name, results in enhanced_results.items():
        assert set(results) == set(config.PERCENTILE_PAIRS), (
            f"{file_name} 百分位數組合錯誤"
        )
    total_enhanced = sum(
        len(results) for results in enhanced_results.values()
    )
    expected_total = len(sample_paths) * len(config.PERCENTILE_PAIRS)
    assert total_enhanced == expected_total, "增強影像總數錯誤"

    print("\n========== 批次實驗驗證 ==========")
    print(f"處理影像總數：{len(enhanced_results)}")
    print(f"每張影像百分位數組數：{len(config.PERCENTILE_PAIRS)}")
    print(f"預期增強影像總數：{expected_total}")
    print(f"實際增強影像總數：{total_enhanced}")
    print("批次實驗驗證成功")

    # 灰階值比例分析
    unique_counts = [s["num_unique"] for s in analyze_result]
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

    print(f"original rms and saturation:{original_rms},{original_saturation}")
    print(f"low_contrast rms, psnr and saturation:{low_rms},{low_psnr},{low_saturation}")
    print(f"enhanced rms, psnr and saturation:{enhanced_rms},{enhanced_psnr},{enhanced_saturation}")



    

    

        

        
