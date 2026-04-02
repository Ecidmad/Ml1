# Создаем функцию
def neuralNetwork(inp, weight):
# рассчитываем прогноз
     prediction = inp * weight
     return prediction

# Используем нейросеть

# Создадим два предсказания

out_1 = neuralNetwork(200, 0.5)
out_2 = neuralNetwork(10, 0.1)

# Выводим результат
print(out_1)
print(out_2)