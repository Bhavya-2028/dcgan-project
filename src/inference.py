import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

MODEL_PATH = "checkpoints/G_leaf_disease_v1.keras"
IMG_SIZE = 64
LATENT_DIM = 100

def show_images(generator, n=16):
    noise = tf.random.normal([n, LATENT_DIM])
    images = generator(noise, training=False)
    images = (images + 1) / 2.0  # [-1,1] → [0,1]

    plt.figure(figsize=(6, 6))
    for i in range(n):
        plt.subplot(4, 4, i + 1)
        plt.imshow(images[i])
        plt.axis("off")

    plt.tight_layout()
    plt.show()   # 👈 THIS OPENS EXTERNAL WINDOW

if __name__ == "__main__":
    generator = tf.keras.models.load_model(MODEL_PATH)
    show_images(generator)
