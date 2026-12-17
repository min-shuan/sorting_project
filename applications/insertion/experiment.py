from applications.insertion.median_filter import median_filter
import numpy as np

def main():
    # 建立 5×5 灰階測試影像，中心的 255 模擬鹽粒雜訊
    image = np.array([
        [10, 10, 10, 10, 10],
        [10, 20, 20, 20, 10],
        [10, 20, 255, 20, 10],
        [10, 20, 20, 20, 10],
        [10, 10, 10, 10, 10]
    ], dtype=np.uint8)

    filtered_image = median_filter(image)

    print(image)
    print(filtered_image)

    assert filtered_image[2,2] == 20


# 直接執行此模組時才進行測試
if __name__ == "__main__":
    main()