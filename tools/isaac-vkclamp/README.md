# isaac-vkclamp (Isaac Sim 5.1 + NVIDIA Driver 595+ Headless RTX Workaround)

Vulkan implicit layer resolving two crashes when running Isaac Sim 5.1 headless RTX rendering / Replicator cameras on RTX 5090 with NVIDIA Driver 595.x:

1. **`librtx.scenedb.plugin.so` SIGSEGV**: Driver 595.71+ reports `maxMemoryAllocationSize = UINT64_MAX`, overflowing a 32-bit instance budget calculation. This layer clamps `maxMemoryAllocationSize` to `4292870144` (~4 GiB).
2. **`libnvidia-gpucomp.so` SIGILL (`ud2` in LLVM GlobalISel)**: `OpLoad` of 128-bit integer vectors from `Uniform` / `StorageBuffer` / `PhysicalStorageBuffer` is folded into `<128 x i1>` loads that GlobalISel fails to legalize. This layer hooks `vkCreateShaderModule` and ORs SPIR-V `MemoryAccess::Volatile` (`0x1`) onto matching integer-vector `OpLoad` instructions.

## Build & Enable

```bash
# Offline build using system Vulkan headers (/usr/include/vulkan)
VULKAN_HEADERS=/usr bash install_clamp_layer.sh /path/to/install/isaac-vkclamp

# Enable before launching Isaac Sim / Isaac Lab
export XDG_CONFIG_DIRS="/path/to/install/isaac-vkclamp/conf:${XDG_CONFIG_DIRS:-/etc/xdg}"
```

Set `VKCLAMP_DISABLE=1` to temporarily bypass the layer.
