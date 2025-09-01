
import numpy as np
import tensorflow as tf

class RecallAtFPRCallback(tf.keras.callbacks.Callback):
    def __init__(self, val_data, target_fpr=1e-3, name_prefix="val"):
        super().__init__()
        self.val_data = val_data
        self.target_fpr = float(target_fpr)
        self.name_prefix = name_prefix

    def on_epoch_end(self, epoch, logs=None):
        y_true_all, y_pred_all = [], []
        if isinstance(self.val_data, tf.data.Dataset):
            for xb, yb in self.val_data:
                yp = self.model.predict(xb, verbose=0)
                if isinstance(yp, dict):
                    first_key = sorted(list(yp.keys()))[0]
                    yp = yp[first_key]
                    yb = yb[first_key]
                y_true_all.append(yb.numpy().reshape(-1))
                y_pred_all.append(yp.reshape(-1))
        else:
            x_val, y_val = self.val_data
            y_pred = self.model.predict(x_val, verbose=0)
            if isinstance(y_pred, dict):
                first_key = sorted(list(y_pred.keys()))[0]
                y_pred = y_pred[first_key]
                y_val = y_val[first_key]
            y_true_all = [y_val.reshape(-1)]
            y_pred_all = [y_pred.reshape(-1)]
        y_true = np.concatenate(y_true_all); y_pred = np.concatenate(y_pred_all)
        order = np.argsort(-y_pred); y_true = y_true[order]
        P = (y_true == 1).sum(); N = (y_true == 0).sum()
        tp = fp = 0; best_recall = 0.0
        for i in range(len(y_true)):
            if y_true[i] == 1: tp += 1
            else: fp += 1
            fpr = fp / max(N, 1)
            if fpr <= self.target_fpr:
                best_recall = tp / max(P, 1)
            else:
                break
        logs = logs or {}
        logs[f"{self.name_prefix}_recall_at_fpr_{self.target_fpr:g}"] = best_recall
        print(f"\n[{self.name_prefix}] recall@fpr={self.target_fpr:g}: {best_recall:.6f}")
