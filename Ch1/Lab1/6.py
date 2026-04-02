def neuralNetwork(inp, weights):

    # weights - является вектором векторов, т.е. мы получаем двумерный массив

    # значений весовых коэффициентов или матрицу

    prediction = [0] * len(weights) #Упростим запись количества прогнозов

    for i in range(len(weights)):

        ws=0 #средневзвешенное значение i выходного нейрона

        for j in range(len(inp)):

            ws += inp[j] * weights[i][j]

        prediction[i] = ws

    return prediction

inp = [50, 165, 45]
# Полученные ручным трудом weights_1 = [0.84, 0.1, 0.1] weights_2 = [0.3, 0.1, 0.7]

weights_1 = [0.2, 0.1, 0.65]

weights_2 = [0.3, 0.1, 0.7]

weights_3 = [0.5, 0.4, 0.34]

weights_4 = [0.4, 0.2, 0.1]

weights = [weights_1, weights_2, weights_3, weights_4]

s = 0.00001
k = 100
while k!=0:
    k -= 1
    output = neuralNetwork(inp, weights)
    dif = output[0]-output[1]
    if abs(dif) < 0.001: break
    elif dif > 0:
        for j in range(len(inp)):
            weights_2[j] += s * inp[j] * min(0.5, abs(dif))
            weights_1[j] -= s * inp[j] * min(0.5, abs(dif))
    else:
        for j in range(len(inp)):
            weights_1[j] += s * inp[j] * min(0.5, abs(dif))
            weights_2[j] -= s * inp[j] * min(0.5, abs(dif))

    for j in range(len(inp)):
        weights_1[j] = max(0.1, weights_1[j])
        weights_2[j] = max(0.1, weights_2[j])
print(neuralNetwork(inp, weights))