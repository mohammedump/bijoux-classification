import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Charger le modèle et les données de validation
model = tf.keras.models.load_model('bijoux_maroc_model.h5')
# (Réutiliser le val_gen du script train.py sans shuffle)

def evaluate_model(val_generator):
    Y_pred = model.predict(val_generator)
    y_pred = np.argmax(Y_pred, axis=1)
    
    print('Confusion Matrix')
    print(confusion_matrix(val_generator.classes, y_pred))
    
    print('Classification Report')
    target_names = list(val_generator.class_indices.keys())
    print(classification_report(val_generator.classes, y_pred, target_names=target_names))
