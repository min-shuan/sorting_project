
def _heapify(data, heap_size, root, key):
    """
    維護 Max Heap 的性質。

    Parameters
    ----------
    data : list
        待排序的資料。
    heap_size : int
        目前 Heap 的有效大小。
    root : int
        目前子樹的根節點索引。
    key : callable
        取得元素排序鍵值的函式。
    """

    while True:
        largest = root
        left = 2 * root + 1
        right = 2 * root + 2

        # 比較左子節點與目前最大值
        if left < heap_size and key(data[left]) > key(data[largest]):
            largest = left

        # 比較右子節點與目前最大值
        if right < heap_size and key(data[right]) > key(data[largest]):
            largest = right

        # 已滿足 Max Heap 性質
        if largest == root:
            break

        # 將最大值交換至根節點
        data[root], data[largest] = data[largest], data[root]

        # 繼續向下調整
        root = largest


def heap_sort(data, key=None):
    """
    使用 Heap Sort 將資料由小至大進行原地排序。

    Parameters
    ----------
    data : list
        待排序的資料。
    key : callable, optional
        自訂排序依據，預設直接比較元素。

    Returns
    -------
    None
        直接修改原始 List，不回傳新 List。
    """

    if key is None:
        key = lambda x: x # 指定回傳值的類型

    n = len(data)

    # Step 1: 建立 Max Heap
    for i in range(n // 2 - 1, -1, -1): # (起點, 終點, 步長)
        _heapify(data, n, i, key)

    # Step 2: 逐次將最大值移至陣列尾端
    for end in range(n - 1, 0, -1):

        # 交換根節點與 Heap 最後一個元素
        data[0], data[end] = data[end], data[0]

        # 縮小 Heap 範圍並重新調整
        _heapify(data, end, 0, key)

# if __name__ == "__main__":

#     test_cases = {
#         "Random": [4, 10, 3, 5, 1],
#         "Sorted": [1, 2, 3, 4, 5],
#         "Reverse": [5, 4, 3, 2, 1],
#         "Duplicates": [3, 1, 3, 2, 1],
#         "All Equal": [5, 5, 5, 5],
#         "Negative": [-3, 5, -1, 0, 2],
#         "Single": [1],
#         "Empty": []
#     }

#     for name, data in test_cases.items():

#         original = data.copy()
#         expected = sorted(data)

#         heap_sort(data)

#         assert data == expected, f"{name} failed"

#         print(f"Test: {name}")
#         print(f"Before: {original}")
#         print(f"After:  {data}")
#         print("Status: PASS")
#         print("-" * 40)

#     print("All tests passed.")