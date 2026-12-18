import random
from common import config

def partition(data,low,high,key):
    pivot_index=random.randint(low,high)
    pivot=key(data[pivot_index])

    lower_than=low
    i=low
    greater_than=high

    while i<=greater_than:
        current=key(data[i])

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

def quick_sort(data,key=None):
    low=0
    high=len(data)-1
    if key is None:
        key=lambda x:x

    _quick_sort(data,low,high,key)

def _quick_sort(data,low,high,key):
    if low>=high:
        return
    lt,gt=partition(data,low,high,key)

    _quick_sort(data,low,lt-1,key)
    _quick_sort(data,gt+1,high,key)

    
if __name__=="__main__":
    random.seed(config.RANDOM_SEED)

    data = [60, 120, 80, 120, 180, 60, 120, 150, 120, 40, 60, 140, 40, 70, 180, 180, 60, 120, 150, 120]

    print("原始資料：", data)

    result_standard=sorted(data)

    result=quick_sort(data)

    print("sorted:",result_standard)
    print("quick_sort:",data)

    assert data == result_standard, "排序結果錯誤"
    assert result is None, "回傳值不符合規格"

    print("Quick Sort 排序驗證成功")