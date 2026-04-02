import numpy as np

class Tensor(object): #создаем класс Tensor, наследуем от object
    def __init__(self, data, creators = None, operation_on_creation = None):
        self.data = np.array(data)
        self.creators = creators
        self.operation_on_creation = operation_on_creation

        self.grad = None # предварительное объявление поля градиента

    def __add__(self, other):
        return Tensor(self.data + other.data, [self,other], "+")

    # реализуем функцию обратного распространения при операции "+". Данная операция характеризуется неизменным градиентом. В случае другой операции градиент необходимо пересчитать
    def backward(self, grad):
        self.grad = grad # сохраняем переданный градиент (по сути дельту) в поле класса
        if self.operation_on_creation == "+":# в таком случае мы должны передать градиент всем создателям данного тензора
            self.creators[0].backward(grad)
            self.creators[1].backward(grad)
    
    def __str__(self):# функция нужна для удобного вывода в консоль
        return str(self.data.__str__())

a_1 = Tensor([1,2,3])
a_2 = Tensor([1,2,3])
a_3 = Tensor([1,2,3])
a_add_1 = a_1 + a_2
a_add_2 = a_2 + a_3
a_add_3 = a_add_1 + a_add_2
a_add_3.backward(Tensor([4,5,3]))
print(a_2.grad)