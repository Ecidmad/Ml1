import numpy as np
from tensor import Tensor
from sgd import SGD

np.random.seed(42)

inp = Tensor([
    [2,3,4],   # 24
    [1,2,3],   # 6
    [3,2,5],   # 30
    [4,1,2],   # 8
    [2,5,3],   # 30
    [3,4,5],   # 60
    [2,5,6],   # 60
    [5,5,2],   # 50
    [6,2,5],   # 60
    [3,6,4],   # 72
    [4,4,4],   # 64
    [5,3,5],   # 75
    [2,6,6],   # 72
    [3,7,3],   # 63
], autograd=True)

true = Tensor([[24],[6],[30],[8],[30],[60],[60],[50],[60],[72],[64],[75],[72],[63]], autograd=True)

weights = [
    Tensor(np.random.randn(3, 10), autograd=True),
    Tensor(np.random.randn(10, 1), autograd=True)
]

sgd = SGD(weights, 0.0001)

for i in range(210):
    pred = inp.dot(weights[0]).relu().dot(weights[1])
    err = (pred - true) * (pred - true)
    err.backward(Tensor(np.ones_like(err.data)))
    sgd.step()
    print(f"Epoch {i}, Error: {err.data.mean():.4f}")

result = Tensor([3,5,4]).dot(weights[0]).relu().dot(weights[1])
print(f"\nРезультат: {result.data[0]:.2f} (ожидается: 60)")