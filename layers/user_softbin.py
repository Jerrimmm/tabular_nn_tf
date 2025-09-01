
import tensorflow as tf

class SoftBinTransform(tf.keras.layers.Layer):
    def __init__(self, num_feature, num_cut, temp):
        super(SoftBinTransform, self).__init__() 
        self.num_feature = num_feature
        self.num_cut = num_cut 
        self.temp = temp
        self.cut_points_list = tf.Variable(tf.random.uniform([self.num_feature,self.num_cut]),trainable=True,name='Cut')

    def call(self, input_tensor):
        cut_points_list = tf.sort(self.cut_points_list,axis=1)
        W_vectorized = tf.repeat(tf.linspace(1.0, self.num_cut + 1.0, self.num_cut + 1)[None], self.num_feature, axis=0)
        cut_points_vectorized = tf.cumsum(tf.pad(-cut_points_list, tf.constant([[0, 0], [1, 0]])), axis=1)
        x = []
        for split in range(self.num_feature):
            x.append(tf.nn.softmax(
                (tf.matmul(input_tensor[:,split:split + 1], W_vectorized[split][None]) + cut_points_vectorized[split]) / self.temp
                ,axis=1))
        x = tf.concat(x,axis=1)
        return x

    def get_config(self):
        base_config = super(SoftBinTransform, self).__init__()
        base_config.update({
            "num_feature": self.num_feature,
            "num_cut": self.num_cut,
            "temp": self.temp
        })
        return base_config
