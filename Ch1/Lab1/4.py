def neuralNetwork(inps, weights):

    prediction = 0

    # В цикле перебора массива весов вычисляем средневзвешенное значение

    # посредством скалярного произведения двух векторов

    for i in range(len(weights)):
        k = inps[i]*weights[i]
        prediction += k
        print(k)

    return prediction

# Используем нейросеть
# Создадим два предсказания

out_1 = neuralNetwork([150, 40], [0.3, 0.5])

out_2 = neuralNetwork([80, 60], [0.1, 1.0])

print("\n", out_1, "\n", out_2)