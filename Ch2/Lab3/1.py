from keras.src.datasets import mnist
import numpy as np

def relu(x):
     return (x < 0) * x

def reluderiv(x):
     return (x > 0)

train_images_count = 1000
test_images_count = 10000
pixels_per_image = 28 * 28
digits_num = 10 
(x_train, y_train),(x_test, y_test) = mnist.load_data()

train_images = x_train[0:train_images_count].reshape(train_images_count, pixels_per_image) / 255 
train_labels = y_train[0:train_images_count]
print(train_labels)

one_hot_labels = np.zeros((len(train_labels), digits_num))
for j in range(len(train_labels)):
     one_hot_labels[j][train_labels[j]] = 1
     train_labels = one_hot_labels
print(train_labels)

