// Vulkan layer that works around two NVIDIA R595+ driver issues with Isaac Sim 5.1 (Kit 107.3):
//
// 1. Clamps maxMemoryAllocationSize (Maintenance3/Vulkan11) and maxBufferSize (Maintenance4/Vulkan13).
//    Isaac Sim's rtx.scenedb (4.5 and 5.1) computes "buffer size instance limit" as
//    maxMemoryAllocationSize / elemSize truncated to 32 bits; a driver that reports UINT64_MAX there
//    (595.71+, 615.71) overflows it and Kit segfaults at renderer startup.
//
// 2. Marks integer-vector OpLoad instructions from StorageBuffer / Uniform / PhysicalStorageBuffer
//    with SPIR-V MemoryAccess::Volatile (0x1) in vkCreateShaderModule.
//    On driver 595.99.02 (Blackwell / RTX 5090), libnvidia-gpucomp.so's LLVM middle-end can fold
//    bit-extractions from a 128-bit integer-vector load (e.g. uvec4 from StorageBuffer) into
//    `load <128 x s1>`, causing GlobalISel (`gisel-legalize`) to trap with `ud2` (SIGILL):
//    `unable to legalize instruction: ... (load (<128 x s1>) from ..., addrspace 1)`.
//    Adding the spec-valid Volatile bit prevents load narrowing/bitcast folding without changing
//    shader semantics or descriptor layouts.
//
// Env:
//   VKCLAMP_MAX_BUFFER_SIZE    clamp to min(reported, value); default 4292870144,
//                              what driver 580/590 reports for maxMemoryAllocationSize
//   VKCLAMP_FORCE_BUFFER_SIZE  replace the reported value before clamping (repro testing)
//   VKCLAMP_NO_SPIRV_PATCH     set to 1 to disable the SPIR-V Volatile-load workaround
//   VKCLAMP_DEBUG              log property structs and SPIR-V patch counts
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#define EXPORT __attribute__((visibility("default")))
#define MAX_ENTRIES 64

typedef struct {
    void *key;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkDestroyInstance destroy;
    PFN_vkGetPhysicalDeviceProperties2 props2;
    PFN_vkGetPhysicalDeviceProperties2 props2_khr;
} InstanceEntry;

typedef struct {
    void *key;
    PFN_vkGetDeviceProcAddr gdpa;
    PFN_vkDestroyDevice destroy;
    PFN_vkCreateShaderModule create_shader_module;
} DeviceEntry;

static InstanceEntry g_instances[MAX_ENTRIES];
static DeviceEntry g_devices[MAX_ENTRIES];
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_logged;
static int g_spirv_logged;
static int g_spirv_patched_shaders;
static int g_spirv_patched_loads;

static void *dispatch_key(const void *handle) { return *(void *const *)handle; }

static InstanceEntry *find_instance(void *key) {
    for (int i = 0; i < MAX_ENTRIES; ++i)
        if (g_instances[i].key == key) return &g_instances[i];
    return NULL;
}

static DeviceEntry *find_device(void *key) {
    for (int i = 0; i < MAX_ENTRIES; ++i)
        if (g_devices[i].key == key) return &g_devices[i];
    return NULL;
}

static uint64_t env_u64(const char *name, uint64_t fallback, int *present) {
    const char *value = getenv(name);
    if (present) *present = value && *value;
    if (!value || !*value) return fallback;
    return strtoull(value, NULL, 0);
}

static void clamp_chain(VkPhysicalDeviceProperties2 *props) {
    int force = 0;
    uint64_t forced = env_u64("VKCLAMP_FORCE_BUFFER_SIZE", 0, &force);
    uint64_t limit = env_u64("VKCLAMP_MAX_BUFFER_SIZE", 4292870144ull, NULL);
    static int debug_count;
    int debug = getenv("VKCLAMP_DEBUG") && debug_count < 400;
    for (VkBaseOutStructure *s = (VkBaseOutStructure *)props->pNext; s; s = s->pNext) {
        if (debug) { ++debug_count; fprintf(stderr, "[vkclamp] props2 sType=%d\n", (int)s->sType); }
        VkDeviceSize *field = NULL;
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES)
            field = &((VkPhysicalDeviceMaintenance3Properties *)s)->maxMemoryAllocationSize;
        else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES)
            field = &((VkPhysicalDeviceVulkan11Properties *)s)->maxMemoryAllocationSize;
        else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES)
            field = &((VkPhysicalDeviceMaintenance4Properties *)s)->maxBufferSize;
        else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES)
            field = &((VkPhysicalDeviceVulkan13Properties *)s)->maxBufferSize;
        if (!field) continue;
        VkDeviceSize before = *field;
        VkDeviceSize value = force ? forced : before;
        *field = value > limit ? limit : value;
        if (g_logged < 8) {
            ++g_logged;
            fprintf(stderr, "[vkclamp] %s sType=%d max size %llu -> %llu\n", props->properties.deviceName, (int)s->sType,
                    (unsigned long long)before, (unsigned long long)*field);
        }
    }
}

static VKAPI_ATTR void VKAPI_CALL clamp_GetPhysicalDeviceProperties2(
    VkPhysicalDevice physical_device, VkPhysicalDeviceProperties2 *props) {
    pthread_mutex_lock(&g_lock);
    InstanceEntry *entry = find_instance(dispatch_key(physical_device));
    PFN_vkGetPhysicalDeviceProperties2 next = entry ? (entry->props2 ? entry->props2 : entry->props2_khr) : NULL;
    pthread_mutex_unlock(&g_lock);
    if (!next) return;
    next(physical_device, props);
    clamp_chain(props);
}

static VKAPI_ATTR void VKAPI_CALL clamp_GetPhysicalDeviceProperties2KHR(
    VkPhysicalDevice physical_device, VkPhysicalDeviceProperties2 *props) {
    pthread_mutex_lock(&g_lock);
    InstanceEntry *entry = find_instance(dispatch_key(physical_device));
    PFN_vkGetPhysicalDeviceProperties2 next = entry ? (entry->props2_khr ? entry->props2_khr : entry->props2) : NULL;
    pthread_mutex_unlock(&g_lock);
    if (!next) return;
    next(physical_device, props);
    clamp_chain(props);
}

static VKAPI_ATTR VkResult VKAPI_CALL clamp_CreateInstance(
    const VkInstanceCreateInfo *info, const VkAllocationCallbacks *alloc, VkInstance *instance) {
    VkLayerInstanceCreateInfo *chain = (VkLayerInstanceCreateInfo *)info->pNext;
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO))
        chain = (VkLayerInstanceCreateInfo *)chain->pNext;
    if (!chain) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    VkResult result = create(info, alloc, instance);
    if (result != VK_SUCCESS) return result;

    pthread_mutex_lock(&g_lock);
    InstanceEntry *entry = find_instance(NULL);
    if (entry) {
        entry->key = dispatch_key(*instance);
        entry->gipa = gipa;
        entry->destroy = (PFN_vkDestroyInstance)gipa(*instance, "vkDestroyInstance");
        entry->props2 = (PFN_vkGetPhysicalDeviceProperties2)gipa(*instance, "vkGetPhysicalDeviceProperties2");
        entry->props2_khr =
            (PFN_vkGetPhysicalDeviceProperties2)gipa(*instance, "vkGetPhysicalDeviceProperties2KHR");
    }
    pthread_mutex_unlock(&g_lock);
    fprintf(stderr, "[vkclamp] layer active on instance %p\n", (void *)*instance);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL clamp_DestroyInstance(VkInstance instance, const VkAllocationCallbacks *alloc) {
    pthread_mutex_lock(&g_lock);
    InstanceEntry *entry = find_instance(dispatch_key(instance));
    PFN_vkDestroyInstance next = entry ? entry->destroy : NULL;
    if (entry) memset(entry, 0, sizeof(*entry));
    pthread_mutex_unlock(&g_lock);
    if (next) next(instance, alloc);
}

static uint32_t *patch_spirv_intvec_loads(const uint32_t *in_words, size_t in_bytes, size_t *out_bytes, int *out_nloads) {
    *out_nloads = 0;
    if (!in_words || in_bytes < 20 || (in_bytes & 3) != 0 || in_words[0] != 0x07230203u) return NULL;
    size_t nwords = in_bytes / 4;
    uint32_t bound = in_words[3];
    if (bound == 0 || bound > 4000000u) return NULL;

    // Per-ID flags:
    //   1 = OpTypeInt
    //   2 = OpTypeVector with OpTypeInt component
    //   4 = OpTypePointer (Uniform/StorageBuffer/PhysicalStorageBuffer) to flag-2 type
    //   8 = SSA pointer value whose result type has flag 4
    uint8_t *flags = (uint8_t *)calloc(bound, 1);
    if (!flags) return NULL;

    // Pass 1A: record types and all pointer-producing SSA values.
    for (size_t i = 5; i < nwords;) {
        uint32_t w = in_words[i];
        uint32_t wc = w >> 16;
        uint32_t op = w & 0xffffu;
        if (wc == 0 || i + wc > nwords) { free(flags); return NULL; }
        if (op == 21 && wc >= 4) { // OpTypeInt
            uint32_t id = in_words[i + 1];
            if (id < bound) flags[id] |= 1;
        } else if (op == 23 && wc >= 4) { // OpTypeVector
            uint32_t id = in_words[i + 1];
            uint32_t comp = in_words[i + 2];
            if (id < bound && comp < bound && (flags[comp] & 1)) flags[id] |= 2;
        } else if (op == 32 && wc >= 4) { // OpTypePointer
            uint32_t id = in_words[i + 1];
            uint32_t sc = in_words[i + 2];
            uint32_t pt = in_words[i + 3];
            // StorageClass: Uniform(2), StorageBuffer(12), PhysicalStorageBuffer(5349)
            if (id < bound && pt < bound && (flags[pt] & 2) && (sc == 2 || sc == 12 || sc == 5349)) {
                flags[id] |= 4;
            }
        } else if (op == 55 || op == 59 || op == 65 || op == 66 || op == 67 || op == 70 ||
                   op == 83 || op == 120 || op == 124 || op == 169 || op == 245) {
            // OpFunctionParameter(55), OpVariable(59), OpAccessChain(65), OpInBoundsAccessChain(66),
            // OpPtrAccessChain(67), OpInBoundsPtrAccessChain(70), OpCopyObject(83),
            // OpConvertUToPtr(120), OpBitcast(124), OpSelect(169), OpPhi(245)
            if (wc >= 3) {
                uint32_t rty = in_words[i + 1];
                uint32_t rid = in_words[i + 2];
                if (rty < bound && rid < bound && (flags[rty] & 4)) flags[rid] |= 8;
            }
        }
        i += wc;
    }

    // Pass 1B: count matching OpLoad instructions and extra words needed.
    size_t extra_words = 0;
    for (size_t i = 5; i < nwords;) {
        uint32_t w = in_words[i];
        uint32_t wc = w >> 16;
        uint32_t op = w & 0xffffu;
        if (op == 61 && wc >= 4) { // OpLoad
            uint32_t rty = in_words[i + 1];
            uint32_t ptr = in_words[i + 3];
            if (rty < bound && ptr < bound && (flags[rty] & 2) && (flags[ptr] & 8)) {
                if (wc == 4) extra_words += 1;
                (*out_nloads)++;
            }
        }
        i += wc;
    }

    if (*out_nloads == 0) { free(flags); return NULL; }

    // Pass 2: emit patched SPIR-V with MemoryAccess::Volatile (0x1) set on matching OpLoad.
    uint32_t *out = (uint32_t *)malloc((nwords + extra_words) * 4);
    if (!out) { free(flags); return NULL; }
    memcpy(out, in_words, 20);

    size_t o = 5;
    for (size_t i = 5; i < nwords;) {
        uint32_t w = in_words[i];
        uint32_t wc = w >> 16;
        uint32_t op = w & 0xffffu;
        if (op == 61 && wc >= 4) {
            uint32_t rty = in_words[i + 1];
            uint32_t ptr = in_words[i + 3];
            if (rty < bound && ptr < bound && (flags[rty] & 2) && (flags[ptr] & 8)) {
                if (wc == 4) {
                    out[o++] = (5u << 16) | 61u;
                    out[o++] = in_words[i + 1];
                    out[o++] = in_words[i + 2];
                    out[o++] = in_words[i + 3];
                    out[o++] = 1u; // MemoryAccess::Volatile
                } else {
                    memcpy(out + o, in_words + i, wc * 4);
                    out[o + 4] |= 1u; // OR MemoryAccess::Volatile
                    o += wc;
                }
                i += wc;
                continue;
            }
        }
        memcpy(out + o, in_words + i, wc * 4);
        o += wc;
        i += wc;
    }

    free(flags);
    *out_bytes = o * 4;
    return out;
}

static VKAPI_ATTR VkResult VKAPI_CALL clamp_CreateShaderModule(
    VkDevice device, const VkShaderModuleCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *alloc, VkShaderModule *pShaderModule) {
    pthread_mutex_lock(&g_lock);
    DeviceEntry *entry = find_device(dispatch_key(device));
    PFN_vkCreateShaderModule next = entry ? entry->create_shader_module : NULL;
    pthread_mutex_unlock(&g_lock);
    if (!next) return VK_ERROR_INITIALIZATION_FAILED;

    const char *no_patch = getenv("VKCLAMP_NO_SPIRV_PATCH");
    if (!pCreateInfo || !pCreateInfo->pCode || (no_patch && !strcmp(no_patch, "1"))) {
        return next(device, pCreateInfo, alloc, pShaderModule);
    }

    size_t patched_bytes = 0;
    int nloads = 0;
    uint32_t *patched = patch_spirv_intvec_loads(pCreateInfo->pCode, pCreateInfo->codeSize, &patched_bytes, &nloads);
    if (!patched) {
        return next(device, pCreateInfo, alloc, pShaderModule);
    }

    VkShaderModuleCreateInfo modified = *pCreateInfo;
    modified.codeSize = patched_bytes;
    modified.pCode = patched;
    VkResult res = next(device, &modified, alloc, pShaderModule);
    free(patched);

    pthread_mutex_lock(&g_lock);
    g_spirv_patched_shaders++;
    g_spirv_patched_loads += nloads;
    if (!g_spirv_logged) {
        g_spirv_logged = 1;
        fprintf(stderr, "[vkclamp] SPIR-V int-vector OpLoad Volatile workaround active\n");
    }
    pthread_mutex_unlock(&g_lock);
    return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL clamp_CreateDevice(VkPhysicalDevice physical_device,
                                                         const VkDeviceCreateInfo *info,
                                                         const VkAllocationCallbacks *alloc, VkDevice *device) {
    VkLayerDeviceCreateInfo *chain = (VkLayerDeviceCreateInfo *)info->pNext;
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO))
        chain = (VkLayerDeviceCreateInfo *)chain->pNext;
    if (!chain) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
    PFN_vkCreateDevice create = (PFN_vkCreateDevice)gipa(VK_NULL_HANDLE, "vkCreateDevice");
    VkResult result = create(physical_device, info, alloc, device);
    if (result != VK_SUCCESS) return result;

    pthread_mutex_lock(&g_lock);
    DeviceEntry *entry = find_device(NULL);
    if (entry) {
        entry->key = dispatch_key(*device);
        entry->gdpa = gdpa;
        entry->destroy = (PFN_vkDestroyDevice)gdpa(*device, "vkDestroyDevice");
        entry->create_shader_module = (PFN_vkCreateShaderModule)gdpa(*device, "vkCreateShaderModule");
    }
    pthread_mutex_unlock(&g_lock);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL clamp_DestroyDevice(VkDevice device, const VkAllocationCallbacks *alloc) {
    pthread_mutex_lock(&g_lock);
    if (getenv("VKCLAMP_DEBUG") && g_spirv_patched_shaders > 0) {
        fprintf(stderr, "[vkclamp] SPIR-V patched %d shaders (%d OpLoad instructions)\n",
                g_spirv_patched_shaders, g_spirv_patched_loads);
    }
    DeviceEntry *entry = find_device(dispatch_key(device));
    PFN_vkDestroyDevice next = entry ? entry->destroy : NULL;
    if (entry) memset(entry, 0, sizeof(*entry));
    pthread_mutex_unlock(&g_lock);
    if (next) next(device, alloc);
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkclamp_GetDeviceProcAddr(VkDevice device, const char *name) {
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)vkclamp_GetDeviceProcAddr;
    if (!strcmp(name, "vkDestroyDevice")) return (PFN_vkVoidFunction)clamp_DestroyDevice;
    if (!strcmp(name, "vkCreateShaderModule")) return (PFN_vkVoidFunction)clamp_CreateShaderModule;
    pthread_mutex_lock(&g_lock);
    DeviceEntry *entry = find_device(dispatch_key(device));
    PFN_vkGetDeviceProcAddr next = entry ? entry->gdpa : NULL;
    pthread_mutex_unlock(&g_lock);
    return next ? next(device, name) : NULL;
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkclamp_GetInstanceProcAddr(VkInstance instance, const char *name) {
    if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)vkclamp_GetInstanceProcAddr;
    if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)clamp_CreateInstance;
    if (!strcmp(name, "vkDestroyInstance")) return (PFN_vkVoidFunction)clamp_DestroyInstance;
    if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)clamp_CreateDevice;
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)vkclamp_GetDeviceProcAddr;
    if (!strcmp(name, "vkDestroyDevice")) return (PFN_vkVoidFunction)clamp_DestroyDevice;
    if (!strcmp(name, "vkCreateShaderModule")) return (PFN_vkVoidFunction)clamp_CreateShaderModule;
    if (!strcmp(name, "vkGetPhysicalDeviceProperties2"))
        return (PFN_vkVoidFunction)clamp_GetPhysicalDeviceProperties2;
    if (!strcmp(name, "vkGetPhysicalDeviceProperties2KHR"))
        return (PFN_vkVoidFunction)clamp_GetPhysicalDeviceProperties2KHR;
    if (instance == VK_NULL_HANDLE) return NULL;
    pthread_mutex_lock(&g_lock);
    InstanceEntry *entry = find_instance(dispatch_key(instance));
    PFN_vkGetInstanceProcAddr next = entry ? entry->gipa : NULL;
    pthread_mutex_unlock(&g_lock);
    return next ? next(instance, name) : NULL;
}
