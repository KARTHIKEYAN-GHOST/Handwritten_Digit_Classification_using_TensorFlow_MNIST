import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

mnist=keras.datasets.mnist
(x_tr,y_tr),(x_te,y_te)=mnist.load_data()
x_tr,x_te=x_tr/255.0,x_te/255.0

model=keras.Sequential([
    keras.layers.Flatten(input_shape=(28,28,1)),
    keras.layers.Dense(128,activation='relu'),
    keras.layers.Dense(10,activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history=model.fit(x_tr,y_tr,validation_split=0.1,epochs=20)

import matplotlib.pyplot as plt

plt.imshow(x_tr[8888])

plt.imshow(x_te[8888])