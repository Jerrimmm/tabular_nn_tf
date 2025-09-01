
from .config import TrainConfig, FeatureConfig, ModelTypeConfig, OptimizerConfig, LossConfig
from .models.build import build_model
from .callbacks.eval_at_fpr import RecallAtFPRCallback
import tensorflow as tf
import numpy as np

def example_dataset(num=2000, cat_features=("country","device"), num_features=("age","score")):
    x_cat = {name: tf.constant(np.random.choice(["a","b","c"], size=(num,1))) for name in cat_features}
    x_num = tf.constant(np.random.randn(num, len(num_features)).astype("float32"))
    y = tf.constant((np.random.rand(num) > 0.8).astype("float32"))
    return ({**x_cat, "num_features": x_num}, y)

def main():
    cfg = TrainConfig(
        optimizer=OptimizerConfig(name="adamw", lr=3e-4, weight_decay=1e-5, clipnorm=1.0),
        loss=LossConfig(name="binary_crossentropy", from_logits=False, label_smoothing=0.0, ignore_index=None),
        model=ModelTypeConfig(num_labels=1, block_type="resnet", block_widths=[256,256,128]),
        features=FeatureConfig(
            cat_features=["country","device"],
            num_features=["age","score"],
            cat_vocab={"country":["a","b","c"], "device":["a","b","c"]},
            embedding_dim=8,
            numerical_preproc=["impute_zero","group_standardize","quantile","softbin","batch_norm"],
            # group quantile
            quantile_group_key="country",
            quantile_output_distribution="uniform",
            quantile_fit_params={"n_quantiles": 100},
            # softbin
            softbin_num_cut=5,
            softbin_temperature=0.2,
            softbin_output="concat",
            # group-wise standardize
            group_norm_key="country",
            group_norm_means={"a":{"age":-0.2,"score":0.5},"b":{"age":0.3,"score":-0.1},"c":{"age":0.0,"score":0.0}},
            group_norm_stds ={"a":{"age":0.8,"score":1.2},"b":{"age":1.1,"score":0.9 }, "c":{"age":1.0,"score":1.0}},
        ),
        mixed_precision=False,
        seed=42,
    )

    # Prepare data first (so we can fit group quantiles)
    (x_train, y_train) = example_dataset(num=8192)
    (x_val, y_val) = example_dataset(num=2048)

    # group quantile fit inputs (numpy)
    x_np = x_train["num_features"].numpy()
    g_np = x_train["country"].numpy().astype(str).reshape(-1)
    quantile_fit_data = {"numerical_features": x_np, "group_values": g_np, "params": {"n_quantiles": 100}}

    model = build_model(cfg, quantile_fit_data=quantile_fit_data); model.summary()

    ds_tr = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(8192).batch(256).prefetch(tf.data.AUTOTUNE)
    ds_va = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(512).prefetch(tf.data.AUTOTUNE)

    cbs = [
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_auc", mode="max"),
        RecallAtFPRCallback((x_val, y_val), target_fpr=1e-3, name_prefix="val"),
    ]

    model.fit(ds_tr, validation_data=ds_va, epochs=10, callbacks=cbs)

if __name__ == "__main__":
    main()
