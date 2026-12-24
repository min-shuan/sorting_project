import numpy as np

def generate_random_data(n, min_value=0, max_value=255, seed=42):
    rng = np.random.default_rng(seed)
    arr = rng.integers(min_value, max_value+1, size = n)

    return arr.tolist()

# 產生三種資料分布
def generate_distributions(data):
    random_arr = data.copy()
    sorted_arr = sorted(data)
    reversed_arr = sorted(data, reverse=True)

    return random_arr, sorted_arr, reversed_arr


def main():
    n=10
    seed=42
    min_value=0
    max_value=255
    test_arr1 = generate_random_data(n,min_value,max_value,seed)
    test_arr2 = generate_random_data(n,min_value,max_value,seed)

    if(np.array_equal(test_arr1, test_arr2)):
        print("arr1==arr2")

    min_value=255
    max_value=255

    test_arr3 = generate_random_data(n,min_value,max_value,seed)
    print(test_arr3)

    data = [7, 2, 7, 4, 1]
    ram, sort, rev = generate_distributions(data)
    print(ram, sort, rev)

if __name__ == "__main__":
    main()