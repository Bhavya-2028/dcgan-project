import tensorflow as tf
from utils.config import load_config
from data_loader import load_dataset
from generator import build_generator
from discriminator import build_discriminator
from dcgan_model import DCGAN

data_cfg = load_config("configs/data_config.yaml")
train_cfg = load_config("configs/train_config.yaml")

dataset = load_dataset(
    data_cfg["data_root"],
    data_cfg["image_size"],
    train_cfg["batch_size"]
)

G = build_generator(train_cfg["latent_dim"])
D = build_discriminator(data_cfg["image_size"])

gan = DCGAN(G, D, train_cfg["latent_dim"])
gan.compile(
    tf.keras.optimizers.Adam(train_cfg["learning_rate"], train_cfg["beta_1"]),
    tf.keras.optimizers.Adam(train_cfg["learning_rate"], train_cfg["beta_1"]),
    tf.keras.losses.BinaryCrossentropy()
)

gan.fit(dataset, epochs=train_cfg["epochs"])
G.save("checkpoints/G_leaf_disease_v1.keras")
