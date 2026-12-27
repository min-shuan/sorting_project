import random
from common import metrics


def insertion_sort(data):

    for i in range(1, len(data)):
        tmp = data[i]
        insert_pos = i
        for j in range(i-1, -1, -1):
            if data[j] > tmp:
                data[j+1] = data[j]
                insert_pos -= 1
            else:
                break
        data[insert_pos] = tmp
    return data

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
