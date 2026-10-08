import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Definir parámetros básicos del entrenamiento
BATCH_SIZE = 32
IMG_HEIGHT = 180
IMG_WIDTH = 180
EPOCHS = 10  # Puedes aumentar las épocas si notas que el modelo necesita aprender más

# Asegúrate de cambiar 'dataset/train' por la ruta real donde tienes tus carpetas de categorías
DATA_DIR = 'dataset'

print("Cargando el conjunto de datos de entrenamiento...")

# 2. Cargar el conjunto de datos de entrenamiento (80% de los datos)
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE
)

# 3. Cargar el conjunto de datos de validación (20% restante para evaluar el rendimiento)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE
)

# Obtener las etiquetas de las clases (nombres de tus carpetas de residuos)
class_names = train_ds.class_names
num_classes = len(class_names)
print("Categorías detectadas:", class_names)

# Optimizar el rendimiento de la carga de datos con caché y prefetch
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 4. Construir el Modelo de Red Neuronal Convolucional (CNN)
model = models.Sequential([
    # Capa de normalización: escala los valores de los píxeles de [0, 255] a [0.0, 1.0]
    layers.Rescaling(1./255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),

    # Bloque 1
    layers.Conv2D(16, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),

    # Bloque 2
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),

    # Bloque 3
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),

    # Regularización para evitar sobreajuste (opcional pero recomendado)
    layers.Dropout(0.2),

    # Aplanar la matriz para conectarla con las capas densas
    layers.Flatten(),

    # Capa densa de razonamiento
    layers.Dense(128, activation='relu'),

    # Capa de salida con tantas neuronas como clases tengas (activación softmax para probabilidades)
    layers.Dense(num_classes, activation='softmax')
])

# 5. Compilar el modelo
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)

# Mostrar un resumen de la arquitectura de la red en la consola
model.summary()

print("\n¡Comenzando el entrenamiento del modelo...")

# 6. Entrenar el modelo
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# 7. Guardar el modelo entrenado
model.save('modelo_residuos.h5')
print("\n¡Entrenamiento finalizado con éxito! El modelo se ha guardado como 'modelo_residuos.h5'.")