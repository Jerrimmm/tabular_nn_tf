
import tensorflow as tf
from .user_quantile import QuantileTransform

class GroupQuantileTransform(tf.keras.layers.Layer):
    def __init__(self, group_names, per_group_quantiles, per_group_references, output_distribution="uniform",
                 default_quantiles=None, default_references=None, name=None):
        super().__init__(name=name)
        self.group_names = list(group_names)
        self.output_distribution = output_distribution
        self.layers_by_group = {}
        for g in self.group_names:
            q = tf.reshape(tf.constant(per_group_quantiles[g], dtype=tf.float32), (-1,1))
            r = tf.reshape(tf.constant(per_group_references[g], dtype=tf.float32), (-1,1))
            self.layers_by_group[g] = QuantileTransform(q, r, self.output_distribution, inverse=False)
        self.default_layer = None
        if default_quantiles is not None and default_references is not None:
            q = tf.reshape(tf.constant(default_quantiles, dtype=tf.float32), (-1,1))
            r = tf.reshape(tf.constant(default_references, dtype=tf.float32), (-1,1))
            self.default_layer = QuantileTransform(q, r, self.output_distribution, inverse=False)

    def call(self, inputs):
        x, g = inputs
        g = tf.squeeze(tf.cast(g, tf.string), axis=-1)
        out = tf.zeros_like(x, dtype=x.dtype)
        mask_any = tf.zeros_like(g, dtype=tf.bool)
        for name, layer in self.layers_by_group.items():
            m = tf.equal(g, name)
            m_float = tf.cast(m, x.dtype)[:, None]
            y = layer(x)
            out = out + y * m_float
            mask_any = tf.logical_or(mask_any, m)
        if self.default_layer is not None:
            m = tf.logical_not(mask_any)
            m_float = tf.cast(m, x.dtype)[:, None]
            y = self.default_layer(x)
            out = out + y * m_float
        return out
