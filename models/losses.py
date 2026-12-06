"""Losses for SRGAN adversarial fine-tuning."""

import tensorflow as tf


class PerceptualLoss(tf.keras.losses.Loss):
    """MSE between frozen VGG19 feature maps for RGB images in [0, 1]."""

    def __init__(self, feature_layer: str = "block5_conv4", name: str = "perceptual_loss"):
        super().__init__(name=name)
        vgg = tf.keras.applications.VGG19(include_top=False, weights="imagenet")
        vgg.trainable = False
        self.feature_extractor = tf.keras.Model(vgg.input, vgg.get_layer(feature_layer).output, name="vgg_features")
        self.feature_extractor.trainable = False

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        true_input = tf.keras.applications.vgg19.preprocess_input(y_true * 255.0)
        pred_input = tf.keras.applications.vgg19.preprocess_input(y_pred * 255.0)
        true_features = self.feature_extractor(true_input, training=False)
        pred_features = self.feature_extractor(pred_input, training=False)
        return tf.reduce_mean(tf.square(true_features - pred_features))


def adversarial_generator_loss(fake_probabilities: tf.Tensor) -> tf.Tensor:
    return tf.reduce_mean(tf.keras.losses.binary_crossentropy(tf.ones_like(fake_probabilities), fake_probabilities))


def discriminator_loss(real_probabilities: tf.Tensor, fake_probabilities: tf.Tensor) -> tf.Tensor:
    real_loss = tf.keras.losses.binary_crossentropy(tf.ones_like(real_probabilities), real_probabilities)
    fake_loss = tf.keras.losses.binary_crossentropy(tf.zeros_like(fake_probabilities), fake_probabilities)
    return 0.5 * (tf.reduce_mean(real_loss) + tf.reduce_mean(fake_loss))
