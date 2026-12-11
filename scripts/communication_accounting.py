import math
from fractions import Fraction

d_model = 16384
d_ff = 53248
num_blocks = 126

num_params = d_model * d_ff * num_blocks * 2
weight_bytes = num_params * 4
weight_gb = weight_bytes / 1e9
print(f"weight storage: {weight_gb:.2f} GB")

optim_bytes = num_params * 4 * 2
optim_gb = optim_bytes / 1e9
print(f"optimizer storage: {optim_gb:.2f} GB")

grad_bytes = num_params * 4
grad_gb = grad_bytes / 1e9
print(f"gradient storage: {grad_gb:.2f} GB")

total_bytes = weight_bytes + optim_bytes + grad_bytes
print(f"total storage: {total_bytes / 1e9:.2f} GB")

# (a) The handout leaves batch size unspecified; use an explicit example.
num_tokens = 4 * 512
activation_bytes = num_tokens * (d_model + d_ff) * num_blocks * 2
total_with_activations = total_bytes + activation_bytes
print(f"saved activations ({num_tokens} tokens): {activation_bytes / 1e9:.3f} GB")
print(f"total including activations: {total_with_activations / 1e9:.3f} GB")
print(f"80 GB GPU capacity equivalent: {math.ceil(Fraction(total_with_activations, 80 * 10**9))}")

# (b) Interpret 'half' as half the activation bytes, not half the tensors.
replicated_activation_bytes = activation_bytes // 2
sharded_bytes = total_bytes + activation_bytes // 2
capacity_bytes = 95 * 10**9
if replicated_activation_bytes >= capacity_bytes:
    raise ValueError("Replicated activations alone exceed the per-device capacity")
num_fsdp = sharded_bytes // (capacity_bytes - replicated_activation_bytes) + 1
device_bytes = replicated_activation_bytes + Fraction(sharded_bytes, num_fsdp)
previous_bytes = replicated_activation_bytes + Fraction(sharded_bytes, num_fsdp - 1)
assert previous_bytes >= capacity_bytes > device_bytes
print(f"FSDP devices for <95 GB: {num_fsdp} ({float(device_bytes) / 1e9:.3f} GB/device)")

# (c) B is global token count; TP shards features, not independent batches.
compute_flops = 460_000_000_000_000
bandwidth = 180_000_000_000
x, y = 16, 4
mesh_x, mesh_y = 2, 1
intensity = Fraction(compute_flops, bandwidth)
global_threshold = x * intensity / mesh_x
chip_threshold = global_threshold / (x * y)
assert y < mesh_y * d_ff / intensity  # TP communication can be hidden.
local_tokens = math.floor(intensity / mesh_x) + 1
global_tokens = x * local_tokens


def forward_times(tokens):
    compute = Fraction(4 * tokens * d_model * d_ff, x * y * compute_flops)
    fsdp = Fraction(4 * d_model * d_ff, y * bandwidth * mesh_x)
    tp = Fraction(4 * tokens * d_model, x * bandwidth * mesh_y)
    return compute, max(fsdp, tp)


# Verify the smallest global batch divisible by X crosses the boundary.
compute, communication = forward_times(global_tokens)
previous_compute, previous_communication = forward_times(global_tokens - x)
assert compute > communication
assert previous_compute <= previous_communication
print(f"Compute-bound threshold: B > {float(global_threshold):.3f} global tokens")
print(f"Amortized per-chip threshold: B/(X*Y) > {float(chip_threshold):.3f} tokens")
print(f"Smallest uniform FSDP batch: {global_tokens} global, {local_tokens} tokens per TP group")
rounded_global = math.ceil(chip_threshold) * x * y
print(f"Rounding to whole amortized tokens/chip: {rounded_global} global tokens")
