# Создаем функцию
def neuralNetwork(inp, weight):
# рассчитываем прогноз
     prediction = inp * weight
     return prediction

# Используем нейросеть
y = [100, 150, 200, 500, 1000]
for i in y:
    out_1 = neuralNetwork(i, 0.5)
    out_2 = neuralNetwork(i, 0.1)
    print(out_1)
    print(out_2, "\n")
