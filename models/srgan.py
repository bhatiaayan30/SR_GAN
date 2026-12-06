"""Composable SRGAN training model."""

import tensorflow as tf

from .discriminator import build_discriminator
from .generator import build_generator
from .losses import PerceptualLoss, adversarial_generator_loss, discriminator_loss


class SRGAN(tf.keras.Model):
    """SRGAN with custom adversarial training and a standard Keras fit interface."""

    def __init__(
        self,
        generator: tf.keras.Model | None = None,
        discriminator: tf.keras.Model | None = None,
        perceptual_weight: float = 1.0,
        adversarial_weight: float = 1e-3,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.generator = generator or build_generator()
        self.discriminator = discriminator or build_discriminator()
        self.perceptual_loss_fn = PerceptualLoss()
        self.perceptual_weight = perceptual_weight
        self.adversarial_weight = adversarial_weight
        self.generator_loss_tracker = tf.keras.metrics.Mean(name="generator_loss")
        self.discriminator_loss_tracker = tf.keras.metrics.Mean(name="discriminator_loss")
        self.perceptual_loss_tracker = tf.keras.metrics.Mean(name="perceptual_loss")
        self.psnr_tracker = tf.keras.metrics.Mean(name="psnr")

    @property
    def metrics(self):
        return [
            self.generator_loss_tracker,
            self.discriminator_loss_tracker,
            self.perceptual_loss_tracker,
            self.psnr_tracker,
        ]

    def compile(self, generator_optimizer, discriminator_optimizer, **kwargs):
        super().compile(**kwargs)
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer

    def call(self, inputs, training=False):
        return self.generator(inputs, training=training)

    def train_step(self, data):
        lr_images, hr_images = data
        with tf.GradientTape() as discriminator_tape:
            generated_images = self.generator(lr_images, training=True)
            real_probabilities = self.discriminator(hr_images, training=True)
            fake_probabilities = self.discriminator(tf.stop_gradient(generated_images), training=True)
            disc_loss = discriminator_loss(real_probabilities, fake_probabilities)
        disc_gradients = discriminator_tape.gradient(disc_loss, self.discriminator.trainable_variables)
        self.discriminator_optimizer.apply_gradients(zip(disc_gradients, self.discriminator.trainable_variables))

        with tf.GradientTape() as generator_tape:
            generated_images = self.generator(lr_images, training=True)
            fake_probabilities = self.discriminator(generated_images, training=False)
            perceptual_loss = self.perceptual_loss_fn(hr_images, generated_images)
            adversarial_loss = adversarial_generator_loss(fake_probabilities)
            gen_loss = self.perceptual_weight * perceptual_loss + self.adversarial_weight * adversarial_loss
        gen_gradients = generator_tape.gradient(gen_loss, self.generator.trainable_variables)
        self.generator_optimizer.apply_gradients(zip(gen_gradients, self.generator.trainable_variables))

        psnr = tf.reduce_mean(tf.image.psnr(hr_images, generated_images, max_val=1.0))
        self.generator_loss_tracker.update_state(gen_loss)
        self.discriminator_loss_tracker.update_state(disc_loss)
        self.perceptual_loss_tracker.update_state(perceptual_loss)
        self.psnr_tracker.update_state(psnr)
        return {metric.name: metric.result() for metric in self.metrics}

    def test_step(self, data):
        lr_images, hr_images = data
        generated_images = self.generator(lr_images, training=False)
        perceptual_loss = self.perceptual_loss_fn(hr_images, generated_images)
        psnr = tf.reduce_mean(tf.image.psnr(hr_images, generated_images, max_val=1.0))
        self.perceptual_loss_tracker.update_state(perceptual_loss)
        self.psnr_tracker.update_state(psnr)
        return {"perceptual_loss": self.perceptual_loss_tracker.result(), "psnr": self.psnr_tracker.result()}
