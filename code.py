import os
import math
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error

INPUT_SIZE = (128, 128)         
CHANNELS = 3                    
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 100
GRU_UNITS = 128
DATA_DIR = r"path_of_your_downloaded_dataset"  
SEED = 42

def prepare_datasets(data_dir, input_size=INPUT_SIZE, batch_size=BATCH_SIZE, seed=SEED):
    """
    Loads only train/ and test/ datasets from directory.
    """
    train_dir = os.path.join(data_dir, "train")
    test_dir  = os.path.join(data_dir, "test")

    if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
        raise ValueError("Please ensure 'train' and 'test' folders exist under dataset/")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        image_size=input_size,
        batch_size=batch_size,
        seed=seed,
        shuffle=True
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        image_size=input_size,
        batch_size=batch_size,
        seed=seed,
        shuffle=False
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)

    def format_image(image, label):
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    train_ds = train_ds.map(format_image).prefetch(tf.data.AUTOTUNE)
    test_ds  = test_ds.map(format_image).prefetch(tf.data.AUTOTUNE)

    return train_ds, test_ds, num_classes, class_names

def build_model(input_shape=(128,128,3), num_classes=2, gru_units=GRU_UNITS):
    inp = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, kernel_size=3, padding="same", activation="relu")(inp)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Conv2D(64, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Conv2D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Conv2D(128, kernel_size=3, padding="same", activation="relu")(x)

    _, H, W, C = x.shape
    if H is None or W is None:
        def reshape_for_gru(t):
            b = tf.shape(t)[0]
            h = tf.shape(t)[1]
            w = tf.shape(t)[2]
            c = tf.shape(t)[3]
            return tf.reshape(t, (b, h*w, c))
        seq = layers.Lambda(reshape_for_gru)(x)
    else:
        seq = layers.Reshape((H*W, C))(x)

    seq = layers.GRU(gru_units, activation='tanh')(seq)

    x = layers.Dense(128, activation='relu')(seq)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs=inp, outputs=out, name="CNN_SpatialGRU")
    return model

def train_and_evaluate(data_dir=DATA_DIR):
    train_ds, test_ds, num_classes, class_names = prepare_datasets(data_dir)

    input_shape = INPUT_SIZE + (CHANNELS,)
    model = build_model(input_shape=input_shape, num_classes=num_classes, gru_units=GRU_UNITS)
    model.summary()

    opt = optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=opt, loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(train_ds, epochs=EPOCHS)

    y_true = []
    y_pred_probs = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_pred_probs.append(preds)
        y_true.append(labels.numpy())

    y_true = np.concatenate(y_true, axis=0)
    y_pred_probs = np.concatenate(y_pred_probs, axis=0)
    y_pred_indices = np.argmax(y_pred_probs, axis=1)

    acc = accuracy_score(y_true, y_pred_indices)
    prec = precision_score(y_true, y_pred_indices, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred_indices, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred_indices, average='weighted', zero_division=0)
    y_true_onehot = tf.keras.utils.to_categorical(y_true, num_classes=num_classes)
    mse = mean_squared_error(y_true_onehot, y_pred_probs)
    rmse = math.sqrt(mse)

    print("\n=== Evaluation Metrics ===")
    print(f"Accuracy   : {acc:.4f}")
    print(f"Precision  : {prec:.4f}")
    print(f"Recall     : {rec:.4f}")
    print(f"F1 Score   : {f1:.4f}")
    print(f"MSE        : {mse:.6f}")
    print(f"RMSE       : {rmse:.6f}")

    return model

if __name__ == "__main__":
    model = train_and_evaluate(DATA_DIR)