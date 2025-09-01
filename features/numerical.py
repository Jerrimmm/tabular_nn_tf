
import tensorflow as tf
from typing import Dict, List
from ..layers.user_quantile import QuantileTransform
from ..layers.user_quantile_group import GroupQuantileTransform
from ..layers.user_softbin import SoftBinTransform

class NumericalPreprocessor(tf.keras.layers.Layer):
    def __init__(self, steps=None, feature_names: List[str]=None,
                 # user quantile
                 quantile_boundaries: Dict[str, List[float]] = None,
                 quantile_references: Dict[str, List[float]] = None,
                 quantile_output_distribution: str = "uniform",
                 quantile_group_key: str | None = None,
                 quantile_boundaries_group: Dict[str, Dict[str, List[float]]] | None = None,
                 quantile_references_group: Dict[str, Dict[str, List[float]]] | None = None,
                 # user softbin
                 softbin_bins: Dict[str, List[float]] = None,  # legacy (unused)
                 softbin_num_cut: int = 10,
                 softbin_temperature: float = 0.1,
                 softbin_output: str = "concat",
                 # group-wise standardization
                 group_norm_key: str | None = None,
                 group_norm_means: Dict[str, Dict[str, float]] | None = None,
                 group_norm_stds: Dict[str, Dict[str, float]] | None = None,
                 group_norm_default_mean: float = 0.0,
                 group_norm_default_std: float = 1.0,
                 name=None):
        super().__init__(name=name)
        self.steps = steps or ["impute_zero", "batch_norm"]
        self.feature_names = feature_names or []
        self.quantile_boundaries = quantile_boundaries or {}
        self.quantile_references = quantile_references or {}
        self.quantile_output_distribution = quantile_output_distribution
        self.quantile_group_key = quantile_group_key
        self.quantile_boundaries_group = quantile_boundaries_group or {}
        self.quantile_references_group = quantile_references_group or {}
        self.softbin_bins = softbin_bins or {}
        self.softbin_num_cut = softbin_num_cut
        self.softbin_temperature = softbin_temperature
        self.softbin_output = softbin_output
        self.bn = tf.keras.layers.BatchNormalization()
        # group-wise norm
        self.group_norm_key = group_norm_key
        self.group_norm_means = group_norm_means or {}
        self.group_norm_stds = group_norm_stds or {}
        self.group_norm_default_mean = group_norm_default_mean
        self.group_norm_default_std = group_norm_default_std

    def build(self, input_shape):
        # group norm assets
        self._have_group = self.group_norm_key is not None or self.quantile_group_key is not None
        if self._have_group:
            # group lookup vocab from provided group-bound tables if available (prefer quantile groups)
            if self.quantile_boundaries_group:
                group_names = sorted(self.quantile_boundaries_group.keys())
            elif self.group_norm_means:
                group_names = sorted(self.group_norm_means.keys())
            else:
                group_names = []
            self.group_lookup = tf.keras.layers.StringLookup(vocabulary=group_names, mask_token=None, num_oov_indices=1, name="group_lookup")
            D = len(self.feature_names)
            def row_for_group(g):
                means, stds = [], []
                for fname in self.feature_names:
                    m = self.group_norm_means.get(g, {}).get(fname, self.group_norm_default_mean)
                    s = self.group_norm_stds.get(g, {}).get(fname, self.group_norm_default_std)
                    stds.append(s); means.append(m)
                return means, stds
            def_means = [self.group_norm_default_mean] * D
            def_stds = [self.group_norm_default_std] * D
            mean_rows = [def_means]; std_rows = [def_stds]
            for g in group_names:
                m, s = row_for_group(g)
                mean_rows.append(m); std_rows.append(s)
            self.group_means = tf.constant(mean_rows, dtype=tf.float32)
            self.group_stds  = tf.constant(std_rows, dtype=tf.float32)

        # per-feature quantile layers (global)
        self._quant_layers = {}
        for name, qs in self.quantile_boundaries.items():
            refs = self.quantile_references.get(name, None)
            if refs is None:
                continue
            q2 = tf.reshape(tf.constant(qs, dtype=tf.float32), (-1,1))
            r2 = tf.reshape(tf.constant(refs, dtype=tf.float32), (-1,1))
            self._quant_layers[name] = QuantileTransform(q2, r2, self.quantile_output_distribution, inverse=False)

        # group-aware quantile layers
        self._quant_group_layers = {}
        if self.quantile_boundaries_group and self.quantile_references_group and self.quantile_group_key is not None:
            group_names = sorted(set(self.quantile_boundaries_group.keys()) & set(self.quantile_references_group.keys()))
            for fname in self.feature_names:
                if all(fname in self.quantile_boundaries_group[g] for g in group_names) and all(fname in self.quantile_references_group[g] for g in group_names):
                    perQ = {g: self.quantile_boundaries_group[g][fname] for g in group_names}
                    perR = {g: self.quantile_references_group[g][fname] for g in group_names}
                    self._quant_group_layers[fname] = GroupQuantileTransform(group_names, perQ, perR, output_distribution=self.quantile_output_distribution, name=f"group_quant_{fname}")

        # softbin layer
        self._softbin_layer = None
        if "softbin" in self.steps and len(self.feature_names) > 0:
            self._softbin_layer = SoftBinTransform(num_feature=len(self.feature_names), num_cut=self.softbin_num_cut, temp=self.softbin_temperature)

    def call(self, x, training=None):
        group = None
        if isinstance(x, (list, tuple)) and len(x) == 2:
            x, group = x[0], x[1]

        # impute
        if "impute_zero" in self.steps:
            x = tf.where(tf.math.is_nan(x), tf.zeros_like(x), x)

        base = x

        # group standardize
        if "group_standardize" in self.steps and group is not None and self.group_norm_key is not None:
            group_flat = tf.squeeze(tf.cast(group, tf.string), axis=-1)
            idx = self.group_lookup(group_flat)
            means = tf.gather(self.group_means, idx)
            stds  = tf.gather(self.group_stds, idx)
            base = (base - means) / tf.maximum(stds, 1e-6)

        # quantile (group-aware preferred)
        if "quantile" in self.steps and (self._quant_group_layers or self._quant_layers):
            cols = tf.unstack(base, axis=-1)
            new_cols = []
            for i, name in enumerate(self.feature_names):
                col = cols[i]
                if name in self._quant_group_layers and group is not None:
                    col = tf.expand_dims(col, axis=-1)
                    col = self._quant_group_layers[name]([col, group])
                    col = tf.squeeze(col, axis=-1)
                else:
                    layer = self._quant_layers.get(name, None)
                    if layer is not None:
                        col = tf.expand_dims(col, axis=-1)
                        col = layer(col)
                        col = tf.squeeze(col, axis=-1)
                new_cols.append(col)
            base = tf.stack(new_cols, axis=-1)

        # softbin
        if "softbin" in self.steps and self._softbin_layer is not None:
            sb = self._softbin_layer(base)
            base = tf.concat([base, sb], axis=-1) if self.softbin_output == "concat" else sb

        if "batch_norm" in self.steps:
            base = self.bn(base, training=training)
        return base

def build_numerical_input(feature_names):
    return tf.keras.Input(shape=(len(feature_names),), dtype=tf.float32, name="num_features")
