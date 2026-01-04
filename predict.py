import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
import os

def predict_and_visualize(img_path, model_path='bijoux_maroc_model.h5'):
    # 1. Charger le modèle
    if not os.path.exists(model_path):
        print(f"Erreur : Le modèle '{model_path}' est introuvable. Lancez d'abord train.py")
        return

    # 2. Charger le modèle
    model = tf.keras.models.load_model(model_path)

    # 3. Définir les classes (doit correspondre à l'ordre utilisé à l'entraînement)
    classes = ['Fès', 'Marrakech-Haouz', 'Moyen Atlas', 'Rif', 'Sahara', 'Souss']

    # 4. Vérifier l'image
    if not os.path.exists(img_path):
        print(f"Erreur : L'image '{img_path}' est introuvable.")
        return

    # 5. Charger et préparer l'image
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_preprocessed = np.expand_dims(img_array, axis=0) / 255.0

    # 6. Faire la prédiction
    predictions = model.predict(img_preprocessed, verbose=0)[0]
    top_idx = int(np.argmax(predictions))
    confidence = float(predictions[top_idx] * 100)

    # 7. Affichage visuel
    plt.figure(figsize=(12, 5))

    # Image testée
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title(f"Prédiction : {classes[top_idx]}\nConfiance : {confidence:.2f}%")
    plt.axis('off')

    # Probabilités
    plt.subplot(1, 2, 2)
    colors = ['gray'] * len(classes)
    colors[top_idx] = 'green'
    plt.barh(classes, predictions * 100, color=colors)
    plt.xlabel('Confiance (%)')
    plt.title('Analyse par région')
    plt.xlim(0, 100)

    plt.tight_layout()
    plt.show()

    print(f"--- Résultat final : {classes[top_idx]} ({confidence:.2f}%) ---")



if __name__ == "__main__":
    predict_and_visualize("fibule-tiznit-1160x1436.jpg")
