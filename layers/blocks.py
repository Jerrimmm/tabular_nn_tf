
import tensorflow as tf

class MLPBlock(tf.keras.layers.Layer):
    def __init__(self, widths, dropout=0.1, activation="gelu", use_bn=True, name=None):
        super().__init__(name=name)
        self.layers_ = []
        for w in widths:
            self.layers_.append(tf.keras.layers.Dense(w))
            self.layers_.append(tf.keras.layers.Activation(activation))
            if use_bn:
                self.layers_.append(tf.keras.layers.BatchNormalization())
            if dropout and dropout > 0:
                self.layers_.append(tf.keras.layers.Dropout(dropout))

    def call(self, x, training=None):
        for l in self.layers_:
            try:
                x = l(x, training=training)
            except TypeError:
                x = l(x)
        return x

class ResBlock(tf.keras.layers.Layer):
    def __init__(self, width, expansion=2.0, dropout=0.1, activation="gelu", use_bn=True, name=None):
        super().__init__(name=name)
        self.width = width
        self.expansion = expansion
        self.dropout = dropout
        self.activation = tf.keras.layers.Activation(activation)
        self.use_bn = use_bn
        self.proj = None

    def build(self, input_shape):
        in_dim = int(input_shape[-1])
        if in_dim != self.width:
            self.proj = tf.keras.layers.Dense(self.width)
        self.fc1 = tf.keras.layers.Dense(int(self.width * self.expansion))
        self.fc2 = tf.keras.layers.Dense(self.width)
        self.bn1 = tf.keras.layers.BatchNormalization() if self.use_bn else None
        self.bn2 = tf.keras.layers.BatchNormalization() if self.use_bn else None
        self.drop = tf.keras.layers.Dropout(self.dropout) if self.dropout and self.dropout > 0 else None

    def call(self, x, training=None):
        shortcut = self.proj(x) if self.proj is not None else x
        out = self.fc1(x)
        if self.bn1: out = self.bn1(out, training=training)
        out = self.activation(out)
        out = self.fc2(out)
        if self.bn2: out = self.bn2(out, training=training)
        if self.drop: out = self.drop(out, training=training)
        out = tf.keras.layers.Add()([shortcut, out])
        out = self.activation(out)
        return out

class ResNetBlock(tf.keras.layers.Layer):
    def __init__(self, widths, dropout=0.1, expansion=2.0, activation="gelu", use_bn=True, name=None):
        super().__init__(name=name)
        self.blocks = [ResBlock(w, expansion=expansion, dropout=dropout, activation=activation, use_bn=use_bn) for w in widths]

    def call(self, x, training=None):
        for b in self.blocks:
            x = b(x, training=training)
        return x
