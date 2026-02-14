import tensorflow as tf

class DCGAN(tf.keras.Model):
    def __init__(self, G, D, latent_dim):
        super().__init__()
        self.G = G
        self.D = D
        self.latent_dim = latent_dim

    def compile(self, g_opt, d_opt, loss_fn):
        super().compile()
        self.g_opt = g_opt
        self.d_opt = d_opt
        self.loss_fn = loss_fn

    def train_step(self, real_imgs):
        batch = tf.shape(real_imgs)[0]
        noise = tf.random.normal((batch, self.latent_dim))

        with tf.GradientTape() as d_tape:
            fake = self.G(noise, training=True)
            d_loss = (
                self.loss_fn(tf.ones_like(self.D(real_imgs))*0.9, self.D(real_imgs)) +
                self.loss_fn(tf.zeros_like(self.D(fake)), self.D(fake))
            )

        d_grads = d_tape.gradient(d_loss, self.D.trainable_weights)
        self.d_opt.apply_gradients(zip(d_grads, self.D.trainable_weights))

        with tf.GradientTape() as g_tape:
            fake = self.G(noise, training=True)
            g_loss = self.loss_fn(tf.ones_like(self.D(fake)), self.D(fake))

        g_grads = g_tape.gradient(g_loss, self.G.trainable_weights)
        self.g_opt.apply_gradients(zip(g_grads, self.G.trainable_weights))

        return {"D_loss": d_loss, "G_loss": g_loss}
