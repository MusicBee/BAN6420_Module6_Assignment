#!/usr/bin/env python3
# NexFord BAN6420 Module 6 Assigment

# Author: Kayode Ogunyemi 
# Fashion MNIST CNN Classification

### IMPORT RELEVANT LIBRARIES
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import datasets, models, layers
from tensorflow.keras.utils import to_categorical











### STEP_1: LOAD FASHION MNIST DATASET 
(train_images, train_labels), (test_images, test_labels) = datasets.fashion_mnist.load_data()



### STEP_2: Preprocess the data
train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255
test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255

### One-hot encode labels
train_labels_cat = to_categorical(train_labels)
test_labels_cat = to_categorical(test_labels)

# Class names
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat','Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']



# STEP_3: BUILD CNN MODEL (6 layers)
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])



# STEP_4: COMPILE THE MODEL
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])



# STEP_5: TRAIN THE MODEL 
print("Training CNN model on Fashion MNIST dataset...")
model.fit(train_images, train_labels_cat, epochs=5, batch_size=64, validation_split=0.1, verbose=2)



# Step_6: EVALUATE MODEL PERFORMANCE
test_loss, test_acc = model.evaluate(test_images, test_labels_cat, verbose=2)
print(f"\nTest Accuracy: {test_acc:.4f}")



# Step_7: PREDICT ON TWO IMAGES
predictions = model.predict(test_images[:2])
predicted_labels = np.argmax(predictions, axis=1)



# Step_8: PRINT PREDICTION
for i in range(2):
    plt.imshow(test_images[i].reshape(28,28), cmap='gray')
    plt.title(f"Predicted: {class_names[predicted_labels[i]]} | Actual: {class_names[test_labels[i]]}")
    plt.axis('off')
    plt.show()
    
      
    

# Step_9: SAVE MODEL
model.save("fashion_cnn_model.h5")
print("Model saved as fashion_cnn_model.h5")


