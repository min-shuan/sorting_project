import random
from common import metrics


def insertion_sort(data):

    arr = data.copy()

    for i in range(1, len(arr)):
        tmp = arr[i]
        insert_pos = i
        for j in range(i-1, -1, -1):
            if arr[j] > tmp:
                arr[j+1] = arr[j]
                insert_pos -= 1
            else:
                break
        arr[insert_pos] = tmp
    return arr

def main():

    random.seed(42)
    data = [random.randint(0, 255) for _ in range(100)]

    data = [1, 2, 3, 4, 5]

    result = insertion_sort(data)

    correctness = metrics.check_sort_correctness(data, result)
    print(correctness)

    expected = sorted(data)
    assert result == expected, "Insertion Sort 排序結果與預期不符"

if __name__ == "__main__":
    main()
