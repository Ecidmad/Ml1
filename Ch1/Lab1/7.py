def neuralNetwork(inp, weights):

    prediction_h = [0] * len(weights[0]) #Прогноз для скрытого слоя

    #Копируем код из прошлого урока для нахождения нейронов на скрытом слое

    for i in range(len(weights[0])):

        ws=0 #средневзвешенное значение i выходного нейрона

        for j in range(len(inp)):

            ws += inp[j] * weights[0][i][j]

        prediction_h[i] = ws

    return prediction_h

    # prediction_out = [0] * len(weights[1]) #Прогноз для выходного слоя

    # for i in range(len(weights[1])):

    #     ws=0 #средневзвешенное значение i выходного нейрона

    #     for j in range(len(prediction_h)):

    #         ws += prediction_h[j] * weights[1][i][j]

    #     prediction_out[i] = ws

    # return prediction_out

inp = [23, 45]

weight_h_1 = [0.01, 0.01] #весовые коэффициенты для первого нейрона скрытого слоя

weight_h_2 = [0.7, 0.2] #весовые коэффициенты для второго нейрона скрытого слоя

weight_out_1 = [1.0, 0.2] #весовые коэффициенты для связи нейронов скрытого слоя и выходного

weight_out_2 = [0.0, 0.0] #весовые коэффициенты для связи нейронов скрытого слоя и выходного

weights_h = [weight_h_1, weight_h_2]

weights_out = [weight_out_1, weight_out_2]

weights = [weights_h, weights_out]

s = 0.001
while True:
    h = neuralNetwork(inp, weights)
    if h[0] > 5 and h[1] > 5:
        break
    if h[0] <= 5:
        for j in range(2):
            weights[0][0][j] += s * inp[j]
    if h[1] <= 5:
        for j in range(2):
            weights[0][1][j] += s * inp[j]
print(weights[0])
print(neuralNetwork(inp, weights))