
def _heapify(data, heap_size, root, key):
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
