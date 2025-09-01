
import tensorflow as tf
from ..config import TrainConfig
from ..layers.blocks import MLPBlock, ResNetBlock
from ..layers.mmoe import MMoE
from ..features.categorical import build_categorical_inputs, CategoricalEncoder
from ..features.numerical import build_numerical_input, NumericalPreprocessor
from ..utils.losses import get_loss
from ..utils.optimizers import get_optimizer
from ..utils.metrics import get_basic_metrics

def _maybe_fit_group_quantiles(cfg: TrainConfig, quantile_fit_data=None):
    """If quantile_group_key is set and fit data provided, compute per-group quantiles using sklearn's QuantileTransformer.
    quantile_fit_data expects:
        - 'numerical_features': np.ndarray of shape [N, D] (order matches cfg.features.num_features)
        - 'group_values': array-like of shape [N] with group strings
        - 'params': dict passed to sklearn QuantileTransformer (optional; fallback to cfg.features.quantile_fit_params)
    Returns updated cfg (mutated in place).
    """
    if quantile_fit_data is None or cfg.features.quantile_group_key is None:
        return cfg
    try:
        import numpy as np
        from sklearn.preprocessing import QuantileTransformer
    except Exception as e:
        print("[build] sklearn not available or import failed; skip group quantile fitting:", e)
        return cfg

    X = quantile_fit_data.get("numerical_features", None)
    g = quantile_fit_data.get("group_values", None)
    if X is None or g is None:
        return cfg

    params = dict(cfg.features.quantile_fit_params or {})
    params.update(quantile_fit_data.get("params", {}))
    params.setdefault("output_distribution", cfg.features.quantile_output_distribution)

    qt_groups = {}
    qt_refs = {}
    g = np.asarray(g).astype(str)
    groups = np.unique(g)
    for grp in groups:
        mask = (g == grp)
        Xg = X[mask]
        if Xg.shape[0] < 2:
            continue
        qt = QuantileTransformer(**params)
        qt.fit(Xg)
        Q = qt.quantiles_.astype("float32")   # [n_quantiles, D]
        R = qt.references_.astype("float32")  # [n_quantiles]
        qt_groups[grp] = {fname: Q[:, j].tolist() for j, fname in enumerate(cfg.features.num_features)}
        qt_refs[grp] = {fname: R.tolist() for fname in cfg.features.num_features}
    cfg.features.quantile_boundaries_group = qt_groups
    cfg.features.quantile_references_group = qt_refs
    return cfg

def build_model(cfg: TrainConfig, quantile_fit_data=None) -> tf.keras.Model:
    tf.keras.utils.set_random_seed(cfg.seed)
    cfg = _maybe_fit_group_quantiles(cfg, quantile_fit_data)
    if cfg.mixed_precision:
        try:
            from tensorflow.keras import mixed_precision as mp
            mp.set_global_policy("mixed_float16")
        except Exception:
            pass

    cat_inputs = build_categorical_inputs(cfg.features.cat_features) if cfg.features.cat_features else {}
    num_input = build_numerical_input(cfg.features.num_features) if cfg.features.num_features else None

    inputs = list(cat_inputs.values())
    if num_input is not None:
        inputs.append(num_input)

    pieces = []
    if cfg.features.cat_features:
        cat_enc = CategoricalEncoder(cfg.features.cat_vocab, embedding_dim=cfg.features.embedding_dim, name="cat_encoder")
        pieces.append(cat_enc(cat_inputs))

    if cfg.features.num_features:
        num_proc = NumericalPreprocessor(
            steps=cfg.features.numerical_preproc,
            feature_names=cfg.features.num_features,
            # user quantile (global + group)
            quantile_boundaries=cfg.features.quantile_boundaries,
            quantile_references=cfg.features.quantile_references,
            quantile_output_distribution=cfg.features.quantile_output_distribution,
            quantile_group_key=cfg.features.quantile_group_key,
            quantile_boundaries_group=cfg.features.quantile_boundaries_group,
            quantile_references_group=cfg.features.quantile_references_group,
            # user softbin
            softbin_num_cut=cfg.features.softbin_num_cut,
            softbin_temperature=cfg.features.softbin_temperature,
            softbin_output=cfg.features.softbin_output,
            # group-wise norm
            group_norm_key=cfg.features.group_norm_key,
            group_norm_means=cfg.features.group_norm_means,
            group_norm_stds=cfg.features.group_norm_stds,
            group_norm_default_mean=cfg.features.group_norm_default_mean,
            group_norm_default_std=cfg.features.group_norm_default_std,
            name="num_proc"
        )
        # pass group key if needed by either group standardize or group quantile
        need_group = (cfg.features.group_norm_key and ("group_standardize" in cfg.features.numerical_preproc)) or (cfg.features.quantile_group_key is not None and ("quantile" in cfg.features.numerical_preproc))
        if need_group and cfg.features.quantile_group_key in cat_inputs:
            pieces.append(num_proc([num_input, cat_inputs[cfg.features.quantile_group_key]]))
        elif need_group and cfg.features.group_norm_key in cat_inputs:
            pieces.append(num_proc([num_input, cat_inputs[cfg.features.group_norm_key]]))
        else:
            pieces.append(num_proc(num_input))

    x = pieces[0] if len(pieces) == 1 else tf.keras.layers.Concatenate()(pieces)

    if cfg.model.block_type == "mlp":
        x = MLPBlock(cfg.model.block_widths, dropout=cfg.model.block_dropout, activation="gelu", use_bn=True, name="backbone_mlp")(x)
    elif cfg.model.block_type == "resnet":
        x = ResNetBlock(cfg.model.block_widths, dropout=cfg.model.block_dropout, expansion=cfg.model.block_expansion, activation="gelu", use_bn=True, name="backbone_resnet")(x)
    elif cfg.model.block_type == "mmoe" or cfg.mmoe.enabled:
        x = MLPBlock([cfg.model.block_widths[0]], dropout=cfg.model.block_dropout, activation="gelu", use_bn=True, name="backbone_proj")(x)
        mmoe = MMoE(num_experts=cfg.mmoe.num_experts, expert_hidden=cfg.mmoe.expert_hidden, expert_dropout=cfg.mmoe.expert_dropout, expert_activation=cfg.mmoe.expert_activation, use_bn=cfg.mmoe.use_bn, task_names=cfg.mmoe.task_names, gate_activation=cfg.mmoe.gate_activation, name="mmoe")
        task_repr = mmoe(x)
        outputs = {}
        for t in cfg.mmoe.task_names:
            h = MLPBlock(cfg.mmoe.task_head_hidden, dropout=cfg.mmoe.task_head_dropout, activation="gelu", use_bn=True, name=f"{t}_head")(task_repr[t])
            logit = tf.keras.layers.Dense(1, name=f"{t}_logits", dtype="float32")(h)
            pred = tf.keras.layers.Activation("sigmoid", name=f"{t}_preds", dtype="float32")(logit)
            outputs[t] = pred
        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="tabular_mmoe")
        loss_fn = get_loss(cfg)
        losses = {t: loss_fn for t in cfg.mmoe.task_names}
        metrics = {t: get_basic_metrics(1) for t in cfg.mmoe.task_names}
        model.compile(optimizer=get_optimizer(cfg), loss=losses, metrics=metrics, run_eagerly=False)
        return model
    else:
        x = MLPBlock(cfg.model.block_widths, dropout=cfg.model.block_dropout, activation="gelu", use_bn=True, name="backbone_default")(x)

    if cfg.model.head_hidden:
        x = MLPBlock(cfg.model.head_hidden, dropout=cfg.model.head_dropout, activation="gelu", use_bn=cfg.model.head_bn, name="head")(x)

    logits = tf.keras.layers.Dense(cfg.model.num_labels, name="logits", dtype="float32")(x)
    outputs = tf.keras.layers.Activation("sigmoid", dtype="float32", name="preds")(logits) if cfg.model.num_labels == 1 else tf.keras.layers.Activation("sigmoid", dtype="float32", name="preds")(logits)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="tabular_model")
    model.compile(optimizer=get_optimizer(cfg), loss=get_loss(cfg), metrics=get_basic_metrics(cfg.model.num_labels), run_eagerly=False)
    return model
