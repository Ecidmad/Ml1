import numpy as np


def neural_networks(inp, weights):
    return inp * weights

def get_error(true_prediction, prediction):
    return (true_prediction - prediction) ** 2

inp = 0.035
weights = np.array([0.2,0.3])
true_predictions = np.array([50,120])
learning_rate = 100

for i in range(100):
    prediction = neural_networks(inp, weights)
    error = get_error(true_predictions, prediction)
    print("Prediction: %s, Weights: %s, Error: %s" %(prediction, weights, error))
    delta = (prediction - true_predictions) * inp * learning_rate
    weights = weights - delta