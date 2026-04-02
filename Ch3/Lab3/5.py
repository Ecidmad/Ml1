from tensor import Tensor as T
from sgd import SGD
import numpy as np

np.random.seed(0)

inp = T([[2,3],[5,10]], autograd=True)
true_predictions = T([[5],[15]], autograd=True)

weights = [
    T(np.random.rand(2,2), autograd=True),
    T(np.random.rand(2,1), autograd=True)
]

sgd = SGD(weights, 0.001)

for i in range(10):
    prediction = inp.dot(weights[0]).dot(weights[1])
    error = (prediction - true_predictions) * (prediction - true_predictions)
    error.backward(T(np.ones_like(error.data)))
    sgd.step()
    print("Error: ", error)

print(weights)
print(T([3,4]).dot(weights[0]).dot(weights[1]))