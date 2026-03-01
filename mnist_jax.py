import time
import jax
import jax.numpy as jnp
from jax import random

import optax
import tensorflow as tf
import tensorflow_datasets as tfds


NUM_CLASSES = 10
BATCH_SIZE = 128
NUM_EPOCHS = 3
LEARNING_RATE = 1e-3


def get_datasets(batch_size=BATCH_SIZE):
    def _prep(example):
        image = example["image"]  # uint8 [28, 28, 1]
        label = example["label"]
        image = tf.cast(example["image"], tf.float32) / 255.0
        # Keep image as [28, 28, 1] for CNN
        return {"image": image, "label": label}

    ds_builder = tfds.builder("mnist")
    ds_builder.download_and_prepare()

    train_ds = ds_builder.as_dataset(split="train", shuffle_files=True)
    test_ds = ds_builder.as_dataset(split="test", shuffle_files=False)

    train_ds = (train_ds
                .shuffle(10_000)
                .map(_prep, num_parallel_calls=tf.data.AUTOTUNE)
                .batch(batch_size)
                .prefetch(tf.data.AUTOTUNE))

    test_ds = (test_ds
               .map(_prep, num_parallel_calls=tf.data.AUTOTUNE)
               .batch(batch_size)
               .prefetch(tf.data.AUTOTUNE))

    # Convert to NumPy generator for JAX
    return tfds.as_numpy(train_ds), tfds.as_numpy(test_ds)


def init_params(key):
    k1, k2, k3, k4 = random.split(key, 4)
    # Conv1: 3x3, 1->32
    conv1_w = random.normal(k1, (3, 3, 1, 32)) * jnp.sqrt(2.0 / (3 * 3 * 1))
    conv1_b = jnp.zeros((32,))
    
    # Conv2: 3x3, 32->64
    conv2_w = random.normal(k2, (3, 3, 32, 64)) * jnp.sqrt(2.0 / (3 * 3 * 32))
    conv2_b = jnp.zeros((64,))
    
    # Flattened size: 28 -> 14 -> 7. 7*7*64 = 3136
    
    # Dense: 3136 -> 128
    dense_w = random.normal(k3, (3136, 128)) * jnp.sqrt(2.0 / 3136)
    dense_b = jnp.zeros((128,))
    
    # Logits: 128 -> 10
    logits_w = random.normal(k4, (128, 10)) * jnp.sqrt(2.0 / 128)
    logits_b = jnp.zeros((10,))
    
    return {
        "conv1_w": conv1_w, "conv1_b": conv1_b,
        "conv2_w": conv2_w, "conv2_b": conv2_b,
        "dense_w": dense_w, "dense_b": dense_b,
        "logits_w": logits_w, "logits_b": logits_b
    }


def apply(params, x: jnp.ndarray) -> jnp.ndarray:
    # x: [batch, 28, 28, 1]
    # Conv1
    x = jax.lax.conv_general_dilated(
        x, params["conv1_w"], window_strides=(1, 1), padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    x = x + params["conv1_b"]
    x = jax.nn.relu(x)
    # Pool1
    x = jax.lax.reduce_window(
        x, -jnp.inf, jax.lax.max, window_dimensions=(1, 2, 2, 1),
        window_strides=(1, 2, 2, 1), padding="VALID"
    )

    # Conv2
    x = jax.lax.conv_general_dilated(
        x, params["conv2_w"], window_strides=(1, 1), padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    x = x + params["conv2_b"]
    x = jax.nn.relu(x)
    # Pool2
    x = jax.lax.reduce_window(
        x, -jnp.inf, jax.lax.max, window_dimensions=(1, 2, 2, 1),
        window_strides=(1, 2, 2, 1), padding="VALID"
    )

    # Flatten
    x = x.reshape((x.shape[0], -1))

    # Dense
    x = jnp.dot(x, params["dense_w"]) + params["dense_b"]
    x = jax.nn.relu(x)
    # Logits
    logits = jnp.dot(x, params["logits_w"]) + params["logits_b"]
    return logits


def cross_entropy_loss(params, batch):
    logits = apply(params, batch["image"])
    labels = batch["label"]
    one_hot = jax.nn.one_hot(labels, NUM_CLASSES)
    loss = optax.softmax_cross_entropy(logits, one_hot).mean()
    return loss


@jax.jit
def update(params, opt_state, batch):
    loss, grads = jax.value_and_grad(cross_entropy_loss)(params, batch)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss


@jax.jit
def accuracy(params, batch):
    logits = apply(params, batch["image"])
    preds = jnp.argmax(logits, axis=-1)
    return jnp.mean(preds == batch["label"])


if __name__ == "__main__":
    # Prefer CPU for debugging / not to disturb TPU users
    import os
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    print("Loading MNIST dataset...")
    train_ds, test_ds = get_datasets()

    key = random.PRNGKey(0)
    params = init_params(key)

    global optimizer
    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(params)

    for epoch in range(1, NUM_EPOCHS + 1):
        start = time.time()
        # Training loop
        for i, batch in enumerate(train_ds):
            params, opt_state, loss = update(params, opt_state, batch)
            if (i + 1) % 100 == 0:
                print(f"Epoch {epoch} step {i+1}: loss={float(loss):.4f}")

        # Evaluation
        test_accs = []
        for batch in test_ds:
            acc = accuracy(params, batch)
            test_accs.append(float(acc))
        mean_acc = sum(test_accs) / len(test_accs)
        dur = time.time() - start
        print(f"Epoch {epoch} done in {dur:.1f}s, test accuracy = {mean_acc*100:.2f}%")

    print("Training finished.")
