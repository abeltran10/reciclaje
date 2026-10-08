import numpy as np
import tensorflow as tf

# 1. Parámetros básicos (deben ser idénticos a los del entrenamiento)
IMG_HEIGHT = 180
IMG_WIDTH = 180

# IMPORTANTE: Debes poner aquí los nombres exactos de tus carpetas (las categorías)
# en orden alfabético estricto, ya que así es como TensorFlow los organiza internamente.
# Ejemplo: ['carton', 'metal', 'papel', 'plastico', 'vidrio']
class_names = ['carton', 'cristal', 'metal', 'plastico']

# 2. Cargar el modelo que guardamos al terminar el entrenamiento
print("Cargando el modelo entrenado...")
model = tf.keras.models.load_model('modelo_residuos.h5')

# 3. Ruta de la imagen de prueba que quieres clasificar
# Cambia esto por la ruta real de una foto en tu computadora
img_path = 'dataset/plastico/prueba_plastico1.jpg'

print(f"Analizando la imagen: {img_path}")

# 4. Cargar la imagen y adaptarla al tamaño que espera la red neuronal (180x180)
img = tf.keras.utils.load_img(
    img_path, target_size=(IMG_HEIGHT, IMG_WIDTH)
)

# Convertir la imagen en una matriz de números y agregarle una dimensión extra
img_array = tf.keras.utils.img_to_array(img)
img_array = tf.expand_dims(img_array, 0)

# 5. Pedirle al modelo que prediga qué es
predictions = model.predict(img_array)
score = tf.nn.softmax(predictions[0])

# 6. Interpretar el resultado
predicted_class = class_names[np.argmax(score)]
confidence = 100 * np.max(score)

print("\n--- RESULTADO DE LA PREDICCIÓN ---")
print(f"El residuo es: {predicted_class.upper()}")
print(f"Nivel de confianza: {confidence:.2f}%")