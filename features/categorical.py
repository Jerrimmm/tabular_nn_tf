
import tensorflow as tf

class CategoricalEncoder(tf.keras.layers.Layer):
    def __init__(self, vocabularies, embedding_dim=16, name=None):
        super().__init__(name=name)
        self.vocabularies = vocabularies
        self.embedding_dim = embedding_dim
        self.lookups = {}
        self.embeds = {}
        self.flatten = tf.keras.layers.Flatten()

    def build(self, input_shape):
        for feat, vocab in self.vocabularies.items():
            self.lookups[feat] = tf.keras.layers.StringLookup(vocabulary=vocab, mask_token=None, num_oov_indices=1, name=f"{feat}_lookup")
            self.embeds[feat] = tf.keras.layers.Embedding(input_dim=self.lookups[feat].vocabulary_size(), output_dim=self.embedding_dim, name=f"{feat}_emb")

    def call(self, inputs):
        pieces = []
        for feat in self.vocabularies.keys():
            x = inputs[feat]
            x = self.lookups[feat](x)
            x = self.embeds[feat](x)
            x = self.flatten(x)
            pieces.append(x)
        return tf.concat(pieces, axis=-1)

def build_categorical_inputs(feature_names):
    return {name: tf.keras.Input(shape=(1,), dtype=tf.string, name=name) for name in feature_names}
