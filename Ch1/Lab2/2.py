import numpy as np
first = np.random.rand(3,3)
second = np.random.rand(3,3)
print(first)
print(second)

ten = np.random.randint(0,10, size=10)
print(ten)


chosen = ten[ten%2==0]
print(chosen)

max = np.max(ten)
min = np.min(ten)
mean = np.mean(ten)
std = np.std(ten)

print("Максимальное значение ",max)
print("Минимальное ", min)
print("Среднее значение ", mean)
print("Стандартное отклонение ", std)