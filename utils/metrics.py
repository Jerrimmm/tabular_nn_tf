
import tensorflow as tf

def get_basic_metrics(num_labels: int):
    if num_labels == 1:
        return [tf.keras.metrics.AUC(curve="ROC", name="auc"),
                tf.keras.metrics.AUC(curve="PR", name="auprc"),
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall")]
    return [tf.keras.metrics.AUC(curve="ROC", multi_label=True, name="auc"),
            tf.keras.metrics.AUC(curve="PR", multi_label=True, name="auprc")]
