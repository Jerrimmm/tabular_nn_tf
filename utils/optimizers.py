
import tensorflow as tf

def get_optimizer(cfg):
    name = cfg.optimizer.name.lower()
    lr = cfg.optimizer.lr
    clipnorm = cfg.optimizer.clipnorm
    weight_decay = float(cfg.optimizer.weight_decay)
    if name == "adamw":
        opt = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay, clipnorm=clipnorm)
    elif name == "adam":
        opt = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=clipnorm)
    else:
        raise ValueError(f"Unsupported optimizer: {name}")
    return opt
