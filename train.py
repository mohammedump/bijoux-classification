import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Configuration
DATASET_PATH = 'dataset_bijoux_regions_maroc/'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 25

# 1. Préparation et Augmentation des données
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# 2. Modèle Transfer Learning (MobileNetV2)
base_model = tf.keras.applications.MobileNetV2(input_shape=(224,224,3), include_top=False, weights='imagenet')
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(train_gen.num_classes, activation='softmax')
])

# 3. Compilation et Entraînement
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("Début de l'entraînement...")
model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)

# 4. Sauvegarde
model.save('bijoux_maroc_model.h5')
print("Modèle sauvegardé sous 'bijoux_maroc_model.h5'")

