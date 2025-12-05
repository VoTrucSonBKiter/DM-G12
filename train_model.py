import json
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score, confusion_matrix

import tensorflow as tf
from tensorflow.keras.layers import Input, Bidirectional, LSTM, Dense, Dropout, BatchNormalization, GlobalAveragePooling1D, concatenate
from tensorflow.keras.layers import MultiHeadAttention
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


def load_data(npz_path="sequences.npz", norm_path="norm_params.json"):
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Missing sequences file: {npz_path}. Run preprocessing first.")
    data = np.load(npz_path)
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    with open(norm_path, "r", encoding="utf-8") as f:
        norm = json.load(f)

    features = norm.get("features")
    target = norm.get("target")
    scale_cols = norm.get("scale_cols")
    params = norm.get("params")

    return X_train, X_test, y_train, y_test, features, target, params


def build_model(seq_len, n_features, lstm_units=64, attn_heads=4, dropout_rate=0.2):
    inp = Input(shape=(seq_len, n_features), name="seq_input")

    # BiLSTM encoder (returns sequences to feed attention)
    x = Bidirectional(LSTM(lstm_units, return_sequences=True), name="bilstm1")(inp)

    # Temporal Self-Attention: use MultiHeadAttention across time
    # Keras MHA expects (batch, time, features)
    attn = MultiHeadAttention(num_heads=attn_heads, key_dim=max(1, n_features // attn_heads), name="mha")
    attn_out = attn(x, x)

    # Pool both paths
    pooled_lstm = GlobalAveragePooling1D(name="pool_lstm")(x)
    pooled_attn = GlobalAveragePooling1D(name="pool_attn")(attn_out)

    # Variable Selection Network (simple gating over features):
    # Compute per-feature weights from pooled_lstm, then apply to last timestep features
    last_step = tf.keras.layers.Lambda(lambda z: z[:, -1, :], name="last_step")(inp)
    gate = Dense(n_features, activation="sigmoid", name="vsn_gate")(pooled_lstm)
    gated = tf.keras.layers.Multiply(name="vsn_mul")([last_step, gate])

    # Concatenate BiLSTM pooled, attention pooled, and gated features
    merged = concatenate([pooled_lstm, pooled_attn, gated], name="concat")
    x = Dense(128, activation="relu")(merged)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)
    x = Dense(64, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)

    out = Dense(1, activation="linear", name="out")(x)

    model = Model(inputs=inp, outputs=out, name="BiLSTM_TFT_simplified")
    return model


def inverse_transform(value_norm, params, target_name):
    # params[target_name] has min and max
    p = params[target_name]
    minv = p["min"]
    maxv = p["max"]
    return value_norm * (maxv - minv) + minv


def evaluate_and_plot(model, history, X_test, y_test, features, params, target_name, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)

    # Predictions (normalized)
    y_pred_norm = model.predict(X_test, verbose=0).flatten()

    # Inverse-transform target
    y_test_real = np.array([inverse_transform(float(v), params, target_name) for v in y_test])
    y_pred_real = np.array([inverse_transform(float(v), params, target_name) for v in y_pred_norm])

    # Previous close: from X_test last timestep close feature
    # Find index of Close in features
    try:
        close_idx = features.index("Close")
    except ValueError:
        # fallback if 'Close' not in features, use 3rd column
        close_idx = 3

    prev_close_norm = X_test[:, -1, close_idx]
    prev_close_real = np.array([inverse_transform(float(v), params, target_name) for v in prev_close_norm])

    # Regression metrics
    mae = mean_absolute_error(y_test_real, y_pred_real)
    # compute RMSE in a backwards-compatible way (some sklearn versions don't support `squared` kwarg)
    rmse = float(np.sqrt(mean_squared_error(y_test_real, y_pred_real)))
    r2 = r2_score(y_test_real, y_pred_real)

    # Convert to Up/Down labels
    y_true_label = (y_test_real > prev_close_real).astype(int)
    y_pred_label = (y_pred_real > prev_close_real).astype(int)

    acc = accuracy_score(y_true_label, y_pred_label)
    f1 = f1_score(y_true_label, y_pred_label, zero_division=0)
    cm = confusion_matrix(y_true_label, y_pred_label)

    metrics = {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2), "Accuracy": float(acc), "F1": float(f1)}

    # Save numeric results
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "confusion_matrix": cm.tolist()}, f, indent=2)

    # Plot loss
    plt.figure(figsize=(8, 4))
    plt.plot(history.history.get("loss", []), label="loss")
    plt.plot(history.history.get("val_loss", []), label="val_loss")
    plt.legend()
    plt.title("Training Loss")
    plt.savefig(os.path.join(out_dir, "loss.png"))
    plt.close()

    # Plot true vs predicted
    plt.figure(figsize=(10, 4))
    plt.plot(y_test_real, label="true")
    plt.plot(y_pred_real, label="predicted")
    plt.legend()
    plt.title("True vs Predicted Close Price (test)")
    plt.savefig(os.path.join(out_dir, "true_vs_pred.png"))
    plt.close()

    # Confusion matrix heatmap
    plt.figure(figsize=(4, 4))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()

    print("Evaluation metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    return metrics, cm


def main():
    # Load preprocessed sequences and normalization params
    X_train, X_test, y_train, y_test, features, target_name, params = load_data()

    seq_len = X_train.shape[1]
    n_features = X_train.shape[2]

    model = build_model(seq_len, n_features)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    model.summary()

    # Callbacks
    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    ckpt = ModelCheckpoint("best_model.h5", save_best_only=True, monitor="val_loss")

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.1,
        epochs=200,
        batch_size=64,
        callbacks=[es, ckpt],
        verbose=2,
    )

    # Evaluate and plot results
    metrics, cm = evaluate_and_plot(model, history, X_test, y_test, features, params, target_name)

    # Decision support: simple threshold on accuracy
    ACC_THRESHOLD = 0.6
    if metrics["Accuracy"] > ACC_THRESHOLD:
        print(f"Model accuracy {metrics['Accuracy']:.3f} > {ACC_THRESHOLD}: Recommend for forecasting.")
    else:
        print(f"Model accuracy {metrics['Accuracy']:.3f} <= {ACC_THRESHOLD}: Consider retraining or tuning.")


if __name__ == "__main__":
    main()
