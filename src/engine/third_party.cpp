#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if VULKAN_HPP_DISPATCH_LOADER_DYNAMIC == 1
#include <vulkan/vulkan.hpp>
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE
#endif
#include <vulkan/vulkan_static_assertions.hpp>
