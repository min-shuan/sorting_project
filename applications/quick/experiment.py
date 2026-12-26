from common import config
import random
import numpy as np
import matplotlib.pyplot as plt
import cv2
import csv
from pathlib import Path

from common.image_loader import(
    get_grayscale,get_image_paths,sample_image_paths
)

from applications.quick.degradation import generate_low_contrast
from applications.quick.visualization import plot_percent_comparison, plot_range_comparison,plot_quick_comparison
from applications.quick.enhance import (sort_pixels,calculate_percent,contrast_stretch,SORT_METHODS,measure_pixel_sort)
from common.metrics import (calculate_rms_contrast,calculate_psnr,calculate_saturation_ratio)

DATASET_DIR=config.ORIGINAL_DIR

def analyze_pixel(image):#計算灰階值大小及重複比例
    num_pixels=image.size

    unique_values,counts=np.unique(image,return_counts=True) #灰階值與數量
    num_unique=len(unique_values)
    num_duplicates=num_pixels-num_unique #計算重複灰階值有多少
    duplicate_ratio=num_duplicates/num_pixels

    min_pixel=int(image.min())
    max_pixel=int(image.max())

    max_index=np.argmax(counts) #重複最多的灰階值
    most_duplicates_pixel=int(unique_values[max_index])
    most_times=int(counts[max_index])

    return {
        "num_pixels": num_pixels,
        "num_unique": num_unique,
        "num_duplicates": num_duplicates,
        "duplicate_ratio": duplicate_ratio,
        "min_pixel": min_pixel,
        "max_pixel": max_pixel,
        "most_duplicates_pixel": most_duplicates_pixel,
        "most_times": most_times
    }

def save_file(image,output_path):
    output_path=Path(output_path)
    success,encoded=cv2.imencode(output_path.suffix,image)#影像陣列編碼,避免中文路徑報錯
    if not success:
        raise ValueError(f"影像編碼失敗：{output_path}")
    encoded.tofile(str(output_path))#寫入檔案

def quick_experiment(sample_paths):

    sorting_times = {
        name: [] for name in SORT_METHODS
    }

    repeats = config.QUICK_VERSION_times

    print("\n========== Quick Sort 效能比較實驗 ==========")

    for index, path in enumerate(sample_paths, start=1):
        image = get_grayscale(path)
        low_contrast = generate_low_contrast(image,80,170)
        expected = sorted(low_contrast.ravel().tolist()) #用於驗證

        print(f"\n[{index}/{len(sample_paths)}] {path.name}")

        # 比較四種排序方法
        for name, sort_func in SORT_METHODS.items():
            random.seed(config.RANDOM_SEED)
            sorted_pixels = sort_pixels(low_contrast,sort_func)

            assert sorted_pixels == expected, (f"{path.name} {name} 排序錯誤")

            elapsed_times = []

            for repeat in range(repeats):
                random.seed(config.RANDOM_SEED + repeat)

                elapsed_ms = measure_pixel_sort(low_contrast,sort_func)
                elapsed_times.append(elapsed_ms)

            image_mean = float(np.mean(elapsed_times))
            sorting_times[name].append(image_mean)
            print(f"{name}：{image_mean:.4f} ms")

    overall_results = {}

    print("\n========== 四種 Quick Sort 平均時間 ==========")

    for name, times in sorting_times.items():
        assert len(times) == len(sample_paths)
        mean_time = float(np.mean(times))
        overall_results[name] = mean_time
        print(f"{name}：{mean_time:.4f} ms")

    return overall_results


if __name__=="__main__":
    low_contrast_dir=config.QUICK_OUTPUT/"low_contrast"
    enhanced_dir=config.QUICK_OUTPUT/"enhanced"
    figures_dir=config.QUICK_OUTPUT/"figures"
    results_path=config.QUICK_OUTPUT/"results.csv"
    range_experiment_path= config.QUICK_OUTPUT / "range_experiment"
    quicksort_version_experiment=config.QUICK_OUTPUT/"quick comparison"

    for output_dir in [low_contrast_dir, enhanced_dir, figures_dir]:
        output_dir.mkdir(parents=True, exist_ok=True)

    print("\n========== 輸出路徑 ==========")
    print(f"低對比影像輸出路徑：{low_contrast_dir}")
    print(f"增強影像輸出路徑：{enhanced_dir}")
    print(f"圖表輸出路徑：{figures_dir}")
    print(f"csv輸出路徑：{results_path}")

    print("Image Loader 匯入成功")
    print(f"資料集路徑：{DATASET_DIR}")
    print(f"Random seed：{config.RANDOM_SEED}")

    image_paths=get_image_paths(DATASET_DIR)
    print(f"影像總數：{len(image_paths)}")

    #sample_paths=sample_image_paths(image_paths,num_samples=config.NUM_TEST_IMAGES,seed=config.RANDOM_SEED)
    sample_paths=sample_image_paths(image_paths,num_samples=20,seed=config.RANDOM_SEED)

    contrast_ranges=config.LOW_CONTRAST_RANGES
    percent_number=config.PERCENTILE_PAIRS
    random.seed(config.RANDOM_SEED)

    analyze_result=[]
    enhanced_results={}
    all_results=[]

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
        for low,high in contrast_ranges:
            low_contrast=generate_low_contrast(image,low,high)

            low_rms=calculate_rms_contrast(low_contrast)
            low_psnr=calculate_psnr(image,low_contrast)
            low_saturation=calculate_saturation_ratio(low_contrast)

            print(f"\n影像名稱：{path.name}")
            print(f"原始灰階範圍：{image.min()}~{image.max()}")
            print(f"低對比灰階範圍：{low_contrast.min()}~{low_contrast.max()}")
        
            assert low_contrast.shape == image.shape, "低對比影像尺寸與原始影像不一致"
            assert low_contrast.dtype == np.uint8, "低對比影像資料型態不為uint8"
            assert low_contrast.min() >= low, "低對比影像灰階值低於下界"
            assert low_contrast.max() <= high, "低對比影像灰階值高於上界"

            low_contrast_output_path = low_contrast_dir / f"{path.stem}_low_{low}_{high}.png"
            save_file(low_contrast, low_contrast_output_path)
            print(f"低對比影像儲存成功：{low_contrast_output_path.name}")
        
            sorted_pixels = sort_pixels(low_contrast)

            #百分比灰階對比拉伸增強
            enhanced_image={}
            for p_low,p_high in percent_number:
                lower_bound=calculate_percent(sorted_pixels,p_low)
                upper_bound=calculate_percent(sorted_pixels,p_high)

                print(f"\nP{p_low}/P{p_high}")
                print(f"灰階下界：{lower_bound:.4f}")
                print(f"灰階上界：{upper_bound:.4f}")

                expected_lower=np.percentile(low_contrast,p_low)
                expected_upper=np.percentile(low_contrast,p_high)

                assert np.isclose(lower_bound,expected_lower),"百分位數下界計算錯誤"
                assert np.isclose(upper_bound,expected_upper),"百分位數上界計算錯誤"

                enhanced=contrast_stretch(low_contrast,lower_bound,upper_bound)
                enhanced_rms=calculate_rms_contrast(enhanced)
                enhanced_psnr=calculate_psnr(image,enhanced)
                enhanced_saturation=calculate_saturation_ratio(enhanced)

                assert enhanced.shape == low_contrast.shape, "對比增強影像尺寸與低對比影像不一致"
                assert enhanced.dtype == np.uint8, "對比增強影像資料型態不為uint8"

                enhanced_output_path = enhanced_dir / f"{path.stem}_enhanced_{low}_{high}_P{p_low}_P{p_high}.png"
                save_file(enhanced, enhanced_output_path)
                print(f"增強影像儲存成功：{enhanced_output_path.name}")      

                enhanced_image[(p_low, p_high)] = {
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                    "image": enhanced
                }

                all_results.append({
                    "file_name":path.name,
                    "mapping_low":low,
                    "mapping_high":high,
                    "actual_min":int(low_contrast.min()),
                    "actual_max":int(low_contrast.max()),
                    "p_low":p_low,
                    "p_high":p_high,
                    "lower_bound":lower_bound,
                    "upper_bound":upper_bound,
                    "original_unique":analyze["num_unique"],
                    "low_unique":len(np.unique(low_contrast)),
                    "enhanced_unique":len(np.unique(enhanced)),
                    "enhanced_min":int(enhanced.min()),
                    "enhanced_max":int(enhanced.max()),
                    "stretch_success":upper_bound>lower_bound,
                    "original_rms":original_rms,
                    "original_saturation":original_saturation["saturation_ratio"],
                    "low_rms":low_rms,
                    "low_psnr":low_psnr,
                    "low_saturation":low_saturation["saturation_ratio"],
                    "enhanced_rms":enhanced_rms,
                    "enhanced_psnr":enhanced_psnr,
                    "enhanced_saturation":enhanced_saturation["saturation_ratio"]
                })

                print(f"增強影像灰階範圍：{enhanced.min()}~{enhanced.max()}")
                print(f"增強影像尺寸：{enhanced.shape}")
                print(f"增強影像資料型態：{enhanced.dtype}")
            
            enhanced_results[path.name] = enhanced_image

            print("\n========== 增強影像儲存結果 ==========")
            for (p_low, p_high), result in enhanced_image.items():
                print(f"P{p_low}/P{p_high}")
                print(f"影像尺寸：{result['image'].shape}")
                print(f"灰階下界：{result['lower_bound']}")
                print(f"灰階上界：{result['upper_bound']}")

            print(f"增強影像總數：{len(enhanced_image)}")

            #增強後灰階直方圖
            figure_output_path = figures_dir / f"{path.stem}_{low}_{high}_comparison.png"
            plot_percent_comparison(image, low_contrast, enhanced_image, f"{path.name} ({low}~{high})", save_path=figure_output_path)
            plt.close()

    print("\n========== 批次實驗驗證 ==========")
    print(f"處理影像總數：{len(sample_paths)}")
    print(f"每張影像低對比範圍組數：{len(contrast_ranges)}")
    print(f"每組低對比影像百分位數組數：{len(percent_number)}")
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

    print("\n========== 整體評估結果 ==========")
    print(f"original rms and saturation:{original_rms},{original_saturation}")
    print(f"low_contrast rms, psnr and saturation:{low_rms},{low_psnr},{low_saturation}")
    print(f"enhanced rms, psnr and saturation:{enhanced_rms},{enhanced_psnr},{enhanced_saturation}")
 # 設定所有影像增強實驗的CSV欄位
    fields = [
        "file_name",
        "mapping_low",
        "mapping_high",
        "actual_min",
        "actual_max",
        "p_low",
        "p_high",
        "lower_bound",
        "upper_bound",
        "original_unique",
        "low_unique",
        "enhanced_unique",
        "enhanced_min",
        "enhanced_max",
        "stretch_success",
        "original_rms",
        "original_saturation",
        "low_rms",
        "low_psnr",
        "low_saturation",
        "enhanced_rms",
        "enhanced_psnr",
        "enhanced_saturation",
    ]

    # 建立CSV並寫入所有影像的增強實驗結果
    with open(
        results_path, "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for result in all_results:
            writer.writerow(result)

    print(f"實驗結果CSV儲存成功：{results_path.name}")


    # 比較Quick Sort的平均排序時間
    overall_results = quick_experiment(sample_paths)
    quicksort_version_experiment.mkdir(
        parents=True,
        exist_ok=True
    )

    plot_quick_comparison(
        overall_results,
        quicksort_version_experiment
    )



    

    

        

        
