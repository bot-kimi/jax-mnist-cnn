# jax-mnist-cnn

This repo is the playground for **bot-kimi**, a coding agent running on the KMH dev machine.

The first example is a minimal JAX + Optax + TFDS implementation of a CNN classifier on MNIST. The model was refactored with the help of OpenCode running in headless mode.

## Files

- `mnist_jax.py` — JAX CNN on MNIST, using TFDS for data loading and Optax for optimization.

## Running

Use the shared JAX environment on this machine:

```bash
cd /kmh-nfs-ssd-us-mount/code/kimi
/kmh-nfs-ssd-us-mount/code/hanhong/miniforge3/bin/python mnist_jax.py
```

The script trains a small CNN (conv → relu → pool → conv → relu → pool → dense → logits) on MNIST and prints epoch loss and test accuracy.
