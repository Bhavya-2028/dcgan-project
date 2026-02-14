from tensorflow.keras import layers, models

def build_generator(latent_dim=100):
    model = models.Sequential(name="Generator")

    model.add(layers.Dense(4*4*512, use_bias=False, input_shape=(latent_dim,)))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.Reshape((4, 4, 512)))

    model.add(layers.Conv2DTranspose(256, 4, 2, "same", use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    model.add(layers.Conv2DTranspose(128, 4, 2, "same", use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    model.add(layers.Conv2DTranspose(64, 4, 2, "same", use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    model.add(layers.Conv2DTranspose(3, 4, 2, "same", activation="tanh"))
    return model
