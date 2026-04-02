import numpy as np
from tensor import Tensor, Linear, Sequential, Sigmoid, Softmax, SGD, MSELoss

np.random.seed(0)

x = Tensor([
    [0,0,0,0], [0,0,0,1], [0,0,1,0], [0,0,1,1],
    [0,1,0,0], [0,1,0,1], [0,1,1,0], [0,1,1,1],
    [1,0,0,0], [1,0,0,1]
], autograd=True)

y = Tensor([
    [1,0,0,0,0,0,0,0,0,0],
    [0,1,0,0,0,0,0,0,0,0],
    [0,0,1,0,0,0,0,0,0,0],
    [0,0,0,1,0,0,0,0,0,0],
    [0,0,0,0,1,0,0,0,0,0],
    [0,0,0,0,0,1,0,0,0,0],
    [0,0,0,0,0,0,1,0,0,0],
    [0,0,0,0,0,0,0,1,0,0],
    [0,0,0,0,0,0,0,0,1,0],
    [0,0,0,0,0,0,0,0,0,1]
], autograd=True)

model = Sequential([
    Linear(4, 15),
    Sigmoid(),
    Linear(15, 10),
    Softmax()
])

sgd = SGD(model.get_parameters(), 0.01)
loss = MSELoss()
epochs = 10000

for epoch in range(epochs):
    predictions = model.forward(x)
    error = loss.forward(predictions, y)
    error.backward(Tensor(np.ones_like(error.data)))
    sgd.step()
    
    if epoch % 1000 == 0:
        print(f"Epoch: {epoch}, Error: {error.data}")

def predict(inp):
    output = model.forward(inp)
    return np.argmax(output.data)

test_data = [
    [0,0,0,0], [0,0,0,1], [0,0,1,0], [0,0,1,1],
    [0,1,0,0], [0,1,0,1], [0,1,1,0], [0,1,1,1],
    [1,0,0,0], [1,0,0,1]
]

for inp in test_data:
    print("------------------------------------")
    print(f"Предсказанная цифра для {inp}:", predict(Tensor([inp])))