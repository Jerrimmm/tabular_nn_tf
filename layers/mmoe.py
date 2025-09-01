
import tensorflow as tf
from .blocks import MLPBlock

class MMoE(tf.keras.layers.Layer):
    def __init__(self, num_experts, expert_hidden, expert_dropout=0.1, expert_activation="gelu",
                 use_bn=True, task_names=None, gate_activation="softmax", name=None):
        super().__init__(name=name)
        self.num_experts = int(num_experts)
        self.task_names = list(task_names or [])
        self.gate_activation = gate_activation
        self.experts = [MLPBlock(expert_hidden, dropout=expert_dropout, activation=expert_activation, use_bn=use_bn, name=f"expert_{i}") for i in range(self.num_experts)]
        self.gates = {t: tf.keras.layers.Dense(self.num_experts, name=f"gate_{t}") for t in self.task_names}
        self.softmax = tf.keras.layers.Activation(self.gate_activation)

    def call(self, x, training=None):
        expert_outputs = [e(x, training=training) for e in self.experts]
        expert_stack = tf.stack(expert_outputs, axis=1)  # [B, E, D]
        outputs = {}
        for t in self.task_names:
            logits = self.gates[t](x)      # [B, E]
            gate = self.softmax(logits)    # [B, E]
            gate = tf.expand_dims(gate, axis=-1)
            mixed = tf.reduce_sum(gate * expert_stack, axis=1)
            outputs[t] = mixed
        return outputs
