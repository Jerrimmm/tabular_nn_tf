
import numpy as np
import tensorflow_probability as tfp
import tensorflow as tf

def tf_interp(x, xs, ys) -> tf.Tensor:
    xs = tf.pad(xs, [[1, 0], [0, 0]], constant_values=xs.dtype.min)
    xs = tf.pad(xs, [[0, 1], [0, 0]], constant_values=xs.dtype.max)
    ys = tf.concat([ys[:1], ys, ys[-1:]], axis=0)
    ms = (ys[1:] - ys[:-1])[..., None] / (xs[1:] - xs[:-1])
    ms = tf.where(tf.abs(xs[1:] - xs[:-1]) < 1e-7, tf.zeros_like(ms), ms)
    ms = tf.pad(ms[:-1], [[1, 1], [0, 0]])
    bs = ys[..., None] - ms*xs
    i = tf.math.argmax(xs[..., tf.newaxis, :, :] > x[..., tf.newaxis, :], axis=-2)
    ms_t = tf.transpose(ms); bs_t = tf.transpose(bs); i_t = tf.transpose(i)
    m_t = tf.gather(ms_t, i_t, axis=1, batch_dims=1)
    b_t = tf.gather(bs_t, i_t, axis=1, batch_dims=1)
    m = tf.transpose(m_t); b = tf.transpose(b_t)
    y = m*x + b
    return y

class QuantileTransform(tf.keras.layers.Layer):
    def __init__(self, quantiles, references, output_distribution, inverse=False):
        super(QuantileTransform, self).__init__() 
        self.quantiles_ = tf.constant(quantiles, name='quantiles')
        self.references_ = tf.constant(references, name='references')
        self.output_distribution = output_distribution
        self.inverse = inverse
        self.normal = tfp.distributions.Normal(loc=0,scale=1)

    def get_config(self):
        base_config = super(QuantileTransform, self).get_config()
        base_config.update({
            "quantiles": self.quantiles_.numpy(),
            "references": self.references_.numpy(),
            "output_distribution": self.output_distribution,
            "inverse": self.inverse
        })
        return base_config

    def call(self, X):
        isfinite_mask = tf.math.is_finite(X)
        X_finite = tf.where(isfinite_mask, X, tf.zeros_like(X))

        if not self.inverse:
            lower_bound_x = self.quantiles_[0]
            upper_bound_x = self.quantiles_[-1]
            lower_bound_y = 0
            upper_bound_y = 1
        else:
            lower_bound_x = 0
            upper_bound_x = 1
            lower_bound_y = self.quantiles_[0]
            upper_bound_y = self.quantiles_[-1]
            if self.output_distribution == "normal":
                X = self.normal.cdf(X)

        BOUNDS_THRESHOLD = 1e-7
        if self.output_distribution == "normal":
            lower_bounds_idx = X - BOUNDS_THRESHOLD < lower_bound_x
            upper_bounds_idx = X + BOUNDS_THRESHOLD > upper_bound_x
        elif self.output_distribution == "uniform":
            lower_bounds_idx = X == lower_bound_x
            upper_bounds_idx = X == upper_bound_x
        else:
            raise ValueError(f'unknown output_distribution: {self.output_distribution}')

        if not self.inverse:
            interpolated = 0.5 * (tf_interp(X_finite, self.quantiles_, self.references_) - tf_interp(-X_finite, -self.quantiles_[::-1], -self.references_[::-1]))
        else:
            interpolated = tf_interp(X_finite, self.quantiles_, self.references_)
        X = tf.where(isfinite_mask, interpolated, X)
        upper_bound_y_like = tf.ones_like(X) * upper_bound_y
        lower_bound_y_like = tf.ones_like(X) * lower_bound_y
        X = tf.where(upper_bounds_idx,upper_bound_y_like, y=X)
        X = tf.where(lower_bounds_idx,lower_bound_y_like, y=X)
        if not self.inverse and self.output_distribution == "normal":
            X = self.normal.quantile(X)
            clip_min = self.normal.quantile(BOUNDS_THRESHOLD)
            clip_max = self.normal.quantile(1.0 - BOUNDS_THRESHOLD)
            X = tf.clip_by_value(X, clip_min, clip_max)
        X = tf.where(isfinite_mask,X,tf.zeros_like(X))
        return X
