import numpy as np
import pandas as pd
import keras 
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense,Conv2D,Flatten

(X_train,y_train),(X_test,y_test) = mnist.load_data()
print(X_train.shape)
print(X_test.shape)

#=== The normal model with no padding invloved ======
model=Sequential()
model.add(Conv2D(32,kernel_size=(3,3),padding='valid',activation='relu',input_shape=(28,28,1)))
model.add(Conv2D(32,kernel_size=(3,3),padding='valid',activation='relu'))
model.add(Conv2D(32,kernel_size=(3,3),padding='valid',activation='relu'))

model.add(Flatten()) #=== converting the data into 1D array ======

model.add(Dense(128,activation='relu'))
model.add(Dense(10,activation='softmax'))
print(model.summary())

#=== The Same model ie padding involved =====
model1=Sequential()

model1.add(Conv2D(32,kernel_size=(3,3),padding='same',activation='relu',input_shape=(28,28,1)))
model1.add(Conv2D(32,kernel_size=(3,3),padding='same',activation='relu'))
model1.add(Conv2D(32,kernel_size=(3,3),padding='same',activation='relu'))

model1.add(Flatten()) #=== converting the data into 1D array ======

model1.add(Dense(128,activation='relu'))
model1.add(Dense(10,activation='softmax'))
print(model1.summary())

