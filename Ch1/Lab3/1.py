import numpy as np

def neural_networks(inp, weights):
    return inp.dot(weights)

def get_error(true_prediction, prediction):
    return (true_prediction - prediction) ** 2

prediction = neural_networks(np.array([150,40]), [0.2, 0.3]) # При 0.2 и 0.5 получается меньше 0.001 разница
print(prediction)

true_prediction = 50
s = 0.001
inp = np.array([150, 40])
weights = [0.2, 0.3]
number = 1
while True:
    prediction = neural_networks(inp, weights)
    error = get_error(true_prediction, prediction)
    
    if error < 0.001:
        break
    
    weights[number] += s

print(prediction)
print(weights)
print(error)