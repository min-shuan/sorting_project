import random
from common import config

#主要方法 three way quicksort
def partition(data,low,high,random_pivot): 
    if random_pivot:
        pivot_index = random.randint(low, high)
    else:
        pivot_index = low

    pivot=data[pivot_index]
    lower_than=low
    i=low
    greater_than=high

    while i<=greater_than:
        current=data[i]

        if current<pivot:
            data[lower_than],data[i]=data[i],data[lower_than]

            lower_than+=1
            i+=1
        elif current>pivot:
            data[i],data[greater_than]=data[greater_than],data[i]

            greater_than-=1
        else:
            i+=1
    return lower_than,greater_than

def quick_sort(data):#入口
    low=0
    high=len(data)-1

    _quick_sort(data,low,high,random_pivot=True)

def _quick_sort(data,low,high,random_pivot):#執行過程
    if low>=high:
        return
    lt,gt=partition(data,low,high,random_pivot)

    _quick_sort(data,low,lt-1,random_pivot)
    _quick_sort(data,gt+1,high,random_pivot)

#以下為測驗用之程式碼
#three way\fixed pivot
def quick_sort_fixed(data):
    low=0
    high=len(data)-1
    _quick_sort(data,low,high,random_pivot=False)
#two way quick sort
def partition_two_way(data, low, high, random_pivot):
    if random_pivot:
        pivot_index = random.randint(low, high)
        data[low], data[pivot_index] = data[pivot_index], data[low]

    pivot = data[low]
    l = low - 1
    r = high + 1

    while True:
        l += 1
        while data[l] < pivot:
            l += 1

        r -= 1
        while data[r] > pivot:
            r -= 1

        if l >= r:
            return r

        data[l], data[r] = data[r], data[l]


def _quick_sort_two_way(data, low, high, random_pivot):
    if low >= high:
        return

    split = partition_two_way(data, low, high, random_pivot)

    _quick_sort_two_way(data, low, split, random_pivot)
    _quick_sort_two_way(data, split + 1, high, random_pivot)

#two way\random pivot
def quick_sort_two_way_random(data):
    _quick_sort_two_way(data, 0, len(data) - 1, True)

#two way\fixed pivot
def quick_sort_two_way(data):
    _quick_sort_two_way(data, 0, len(data) - 1, False)

    
if __name__=="__main__":
    random.seed(config.RANDOM_SEED)

    data = [60, 120, 80, 120, 180, 60, 120, 150, 120, 40, 60, 140, 40, 70, 180, 180, 60, 120, 150, 120]
    print("原始資料：", data)
    result_standard=sorted(data)
    result=quick_sort_fixed(data)

    print("sorted:",result_standard)
    print("quick_sort:",data)

    if(result_standard==data):
        print("Quick Sort 排序驗證成功")

    #測試用
    algorithms = {
        "Two-way Fixed": quick_sort_two_way,
        "Two-way Random": quick_sort_two_way_random,
        "Three-way Fixed": quick_sort_fixed,
        "Three-way Random": quick_sort
    }

    print("原始資料：", data)
    print("標準排序：", result_standard)

    for name, sort_func in algorithms.items():
        random.seed(config.RANDOM_SEED)
        test_data = data.copy()

        result = sort_func(test_data)
        print(f"\n{name}：{test_data}")

        if(result_standard==data):
            print(f"{name}排序驗證成功")