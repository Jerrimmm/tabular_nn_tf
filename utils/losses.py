
import tensorflow as tf

def get_loss(cfg):
    name = cfg.loss.name.lower()
    from_logits = cfg.loss.from_logits
    label_smoothing = cfg.loss.label_smoothing
    ignore_index = cfg.loss.ignore_index
    if name == "binary_crossentropy":
        base = tf.keras.losses.BinaryCrossentropy(from_logits=from_logits, label_smoothing=label_smoothing, reduction=tf.keras.losses.Reduction.NONE)
    elif name == "binary_focal_crossentropy":
        base = tf.keras.losses.BinaryFocalCrossentropy(from_logits=from_logits, apply_class_balancing=True, reduction=tf.keras.losses.Reduction.NONE)
    else:
        raise ValueError(f"Unsupported loss: {name}")
    def masked_loss(y_true, y_pred):
        loss = base(y_true, y_pred)
        if ignore_index is None:
            return tf.reduce_mean(loss)
        mask = tf.not_equal(y_true, ignore_index)
        mask = tf.cast(mask, loss.dtype)
        loss = tf.where(mask > 0, loss, tf.zeros_like(loss))
        denom = tf.reduce_sum(mask) + 1e-8
        return tf.reduce_sum(loss) / denom
    return masked_loss
