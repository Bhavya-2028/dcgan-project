from tensorflow.keras import layers, models

def build_discriminator(img_size=64):
    model = models.Sequential(name="Discriminator")

    model.add(layers.Conv2D(64, 4, 2, "same",
                            input_shape=(img_size, img_size, 3)))
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Dropout(0.3))

    model.add(layers.Conv2D(128, 4, 2, "same"))
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Dropout(0.3))

    model.add(layers.Flatten())
    model.add(layers.Dense(1, activation="sigmoid"))
    return model
