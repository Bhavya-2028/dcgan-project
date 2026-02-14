import tensorflow as tf

def load_dataset(path, img_size, batch_size):
    ds = tf.keras.preprocessing.image_dataset_from_directory(
        path,
        label_mode=None,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        shuffle=True
    )
    ds = ds.map(lambda x: (x / 127.5) - 1.0)
    return ds.prefetch(tf.data.AUTOTUNE)
