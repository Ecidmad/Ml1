import numpy as np

def neuralNetwork(inp, weights):
    prediction_h = inp.dot(weights[0])
    prediction_mid = prediction_h.dot(weights[1])
    prediction_out = prediction_mid.dot(weights[2])
    return prediction_out

inp = np.array([23, 45])
weight_h_1 = [0.4, 0.1]
weight_h_2 = [0.3, 0.2]
weights_h_3 = [0.6, 0.2]
w_mid_1 = [1, 0, 0]
w_mid_2 = [0, 1, 0]
w_mid_3 = [0, 0, 1]
weight_out_1 = [0.4, 0.1]
weight_out_2 = [0.3, 0.1]
weights_out_3 = [0.7, 0.4]

w_mid = np.array([w_mid_1, w_mid_2, w_mid_3])
weights_h = np.array([weight_h_1, weight_h_2, weights_h_3]).T
weights_out = np.array([weight_out_1, weight_out_2, weights_out_3])

# w1 = np.random.rand(2,3) При замене весов на случайные с Numpy
# w2 = np.random.rand(3,3)
# w3 = np.random.rand(3,2)
# weights = [w1, w2, w3]
# print(w1)
# print(w2)
# print(w3)

print(weights_h)
print(w_mid)
print(weights_out)
weights = [weights_h, w_mid, weights_out]
print(neuralNetwork(inp, weights))