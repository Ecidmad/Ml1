import numpy as np

def neural_networks(inp, weight):
    return inp * weight

def get_error(true_prediction, prediction):
    return (true_prediction - prediction) ** 2

inp = 90
weight = 0.01
k=0
true_prediction = 0.5
learning_rate = 0.0001 #alpha-коэффициент


for i in range(100): #Итерации (эпохи)
    print(k)
    k+=1
    prediction = neural_networks(inp, weight)
    error = get_error(true_prediction, prediction)
    print("Prediction: %.10f, Weight: %.10f, Error: %.20f" %(prediction, weight, error))
    delta = (prediction - true_prediction) * inp * learning_rate #Градиент с учетом скорости обучения
    weight = weight - delta
print(get_error(true_prediction, neural_networks(inp, weight)))