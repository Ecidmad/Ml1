import numpy as np
from keras.src.datasets import mnist

def relu(x):
    return (x > 0) * x

def reluderiv(x):
    return (x > 0).astype(float)

train_images_count = 1000
test_images_count = 10000
pixels_per_image = 28 * 28
digits_num = 10

(x_train, y_train), (x_test, y_test) = mnist.load_data()

train_images = x_train[:train_images_count].reshape(train_images_count, pixels_per_image) / 255
train_labels_original = y_train[:train_images_count]

test_images = x_test[:test_images_count].reshape(test_images_count, pixels_per_image) / 255
test_labels_original = y_test[:test_images_count]

train_labels = np.zeros((len(train_labels_original), digits_num))
for i in range(len(train_labels_original)):
    train_labels[i][train_labels_original[i]] = 1

test_labels = np.zeros((len(test_labels_original), digits_num))
for i in range(len(test_labels_original)):
    test_labels[i][test_labels_original[i]] = 1

np.random.seed(2)
hidden_size = 100

weight_hid = 0.2 * np.random.random((pixels_per_image, hidden_size)) - 0.1
weight_out = 0.2 * np.random.random((hidden_size, digits_num)) - 0.1

learning_rate = 0.01
num_epoch = 100
dropout_rate = 0.3

for epoch in range(num_epoch):
    correct_answers = 0
    for j in range(len(train_images)):
        layer_in = train_images[j:j+1]
        layer_hid = relu(np.dot(layer_in, weight_hid))

        #Dropout маска с заданной вероятностью
        dropout_mask = np.random.binomial(1, 1 - dropout_rate, size=layer_hid.shape)
        #Компенсирующий коэффициент
        scale_factor = 1 / (1 - dropout_rate)
        layer_hid = layer_hid * dropout_mask * scale_factor

        layer_out = np.dot(layer_hid, weight_out)
        
        if np.argmax(layer_out) == np.argmax(train_labels[j:j+1]):
            correct_answers += 1
        
        layer_out_delta = layer_out - train_labels[j:j+1]
        layer_hid_delta = layer_out_delta.dot(weight_out.T) * reluderiv(layer_hid) * dropout_mask
        
        weight_out -= learning_rate * layer_hid.T.dot(layer_out_delta)
        weight_hid -= learning_rate * layer_in.T.dot(layer_hid_delta)
    
    print(f"Эпоха {epoch + 1}: Точность = {correct_answers * 100 / len(train_images):.2f}%")

correct_answers = 0
for j in range(len(test_images)):
    layer_in = test_images[j:j + 1]
    layer_hid = relu(np.dot(layer_in, weight_hid))
    layer_out = np.dot(layer_hid, weight_out)
    
    if np.argmax(layer_out) == np.argmax(test_labels[j:j + 1]):
        correct_answers += 1

print(f"\nТочность на тестовых данных: {correct_answers * 100 / len(test_images):.2f}%")