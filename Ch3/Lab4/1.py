from tensor import Tensor, Linear, Sequential, ReLU, SGD, MSELoss
import numpy as np

np.random.seed(0)
inp = Tensor([[2,3],[5,10]], autograd=True)
true = Tensor([[5],[15]], autograd=True)

model = Sequential([
    Linear(2, 4),
    ReLU(),
    Linear(4, 1)
])

sgd = SGD(model.get_parameters(), 0.001)

for i in range(1000):
    pred = model.forward(inp)
    loss = MSELoss().forward(pred, true)
    loss.backward(Tensor(np.ones_like(loss.data)))
    sgd.step()

print(model.forward(Tensor([3,4])))