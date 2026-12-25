# We referred to Haiku's ResNet implementation:
# https://github.com/deepmind/dm-haiku/blob/main/haiku/_src/nets/resnet.py

import haiku as hk
import jax
import jax.numpy as jnp


class BlockV1(hk.Module):
    def __init__(self, num_channels, decay_rate, kernel_shape, name="BlockV1"):
        super(BlockV1, self).__init__(name=name)
        self.num_channels = num_channels
        self.decay_rate = decay_rate
        self.kernel_shape = kernel_shape

    def __call__(self, x, is_training, test_local_stats):
        i = x
        x = hk.Conv2D(self.num_channels, kernel_shape=self.kernel_shape)(x)
        x = hk.BatchNorm(True, True, self.decay_rate)(x, is_training, test_local_stats)
        x = jax.nn.relu(x)
        x = hk.Conv2D(self.num_channels, kernel_shape=self.kernel_shape)(x)
        x = hk.BatchNorm(True, True, self.decay_rate)(x, is_training, test_local_stats)
        return jax.nn.relu(x + i)


class BlockV2(hk.Module):
    def __init__(self, num_channels, decay_rate, kernel_shape, name="BlockV2"):
        super(BlockV2, self).__init__(name=name)
        self.num_channels = num_channels
        self.decay_rate = decay_rate
        self.kernel_shape = kernel_shape

    def __call__(self, x, is_training, test_local_stats):
        i = x
        x = hk.BatchNorm(True, True, self.decay_rate)(x, is_training, test_local_stats)
        x = jax.nn.relu(x)
        x = hk.Conv2D(self.num_channels, kernel_shape=self.kernel_shape)(x)
        x = hk.BatchNorm(True, True, self.decay_rate)(x, is_training, test_local_stats)
        x = jax.nn.relu(x)
        x = hk.Conv2D(self.num_channels, kernel_shape=self.kernel_shape)(x)
        return x + i


class AZNet(hk.Module):
    """AlphaZero NN architecture."""

    def __init__(
        self,
        num_actions,
        num_channels: int = 64,
        num_blocks: int = 5,
        decay_rate: float = 0.9,
        kernel_shape: int = 3,   # kernel shape when doing initial conv2D layers in resnet blocks
        resnet_v2: bool = True,
        train_policy_network: bool = True,
        num_value_channels: int = 1,
        value_tanh: bool = True,   # False: the value head emits raw logits
        dtype=jnp.float32,
        name="az_net",
     ):
         super().__init__(name=name)
         self.num_actions = num_actions
         self.num_channels = num_channels
         self.num_blocks = num_blocks
         self.decay_rate = decay_rate
         self.kernel_shape = kernel_shape
         self.resnet_v2 = resnet_v2
         self.train_policy_network = train_policy_network
         self.num_value_channels = num_value_channels
         self.value_tanh = value_tanh
         self.dtype = dtype
         self.resnet_cls = BlockV2 if resnet_v2 else BlockV1

    def __call__(self, x, is_training, test_local_stats):
        x = x.astype(self.dtype)
        x = hk.Conv2D(self.num_channels, kernel_shape=self.kernel_shape)(x)

        if not self.resnet_v2:
            x = hk.BatchNorm(True, True, self.decay_rate)(x, is_training, test_local_stats)
            x = jax.nn.relu(x)

        for i in range(self.num_blocks):
            x = self.resnet_cls(self.num_channels, self.decay_rate, self.kernel_shape, name=f"block_{i}")(
                x, is_training, test_local_stats
            )

        if self.resnet_v2:
            x = hk.BatchNorm(True, True, self.decay_rate)(x, is_training, test_local_stats)
            x = jax.nn.relu(x)

        # policy head
        if self.train_policy_network:
            logits = hk.Conv2D(output_channels=2, kernel_shape=1)(x)
            logits = hk.BatchNorm(True, True, self.decay_rate)(logits, is_training, test_local_stats)
            logits = jax.nn.relu(logits)
            logits = hk.Flatten()(logits)
            logits = hk.Linear(self.num_actions)(logits)
        else:
            logits = None

        # value head
        v = hk.Conv2D(output_channels=1, kernel_shape=1)(x)
        v = hk.BatchNorm(True, True, self.decay_rate)(v, is_training, test_local_stats)
        v = jax.nn.relu(v)
        v = hk.Flatten()(v)
        v = hk.Linear(self.num_channels)(v)
        v = jax.nn.relu(v)
        v = hk.Linear(self.num_value_channels)(v)
        if self.value_tanh:
            v = jnp.tanh(v)

        return logits, v


# Backgammon boards are (24, 1, C): with SAME padding a 3x3 kernel only ever
# applies its middle column, so (3, 1) kernels compute the same function at a
# third of the cost.
BACKGAMMON_KERNEL_SHAPE = (3, 1)


def squeeze_width1_conv_kernels(params):
    """Convert 3x3 conv kernels (checkpoints trained before the switch) to the
    equivalent (3, 1) kernels by keeping the middle column."""
    return jax.tree_util.tree_map(
        lambda w: w[:, 1:2] if w.ndim == 4 and w.shape[1] == 3 else w, params)


def set_mixed_precision_policy(compute_dtype):
    """float32 params and state with compute in compute_dtype (BatchNorm in
    float32).  Training needs float32 master weights: small Adam updates
    round away entirely in bfloat16 params."""
    import jmp
    f32 = jnp.float32
    low = jmp.Policy(param_dtype=f32, compute_dtype=compute_dtype, output_dtype=compute_dtype)
    hk.mixed_precision.set_policy(AZNet, jmp.Policy(param_dtype=f32, compute_dtype=compute_dtype, output_dtype=f32))
    hk.mixed_precision.set_policy(hk.Conv2D, low)
    hk.mixed_precision.set_policy(hk.Linear, low)
    hk.mixed_precision.set_policy(hk.BatchNorm, jmp.Policy(param_dtype=f32, compute_dtype=f32, output_dtype=compute_dtype))
