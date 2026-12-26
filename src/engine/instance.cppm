module;

#include <algorithm>
#include <cstdint>
#include <format>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

#include <vulkan/vulkan.hpp>

export module instance;

import log;

namespace vktf {

/**
 * @brief An abstraction for a Vulkan instance.
 * @details This class handles the initialization of instance-level function pointers via dynamic loading (if enabled),
 *          validation of required instance layers and extensions, and the lifetime management of a Vulkan instance.
 * @see https://registry.khronos.org/vulkan/specs/latest/man/html/VkInstance.html VkInstance
 */
export class [[nodiscard]] Instance {
public:
  /** @brief The parameters for creating an @ref Instance. */
  struct [[nodiscard]] CreateInfo {
    /** @brief The application info to provide to the Vulkan implementation. */
    const vk::ApplicationInfo& application_info;

    /** @brief The instance layers required by the application. */
    std::span<const char* const> required_layers;

    /** @brief The instance extensions required by the application. */
    std::span<const char* const> required_extensions;

    /**
     * @brief The log for writing Vulkan messages when @c VK_EXT_debug_utils is enabled.
     * @warning The caller is responsible for ensuring the log outlives the instance.
     */
    Log& log;
  };

  /**
   * @brief Creates an @ref Instance.
   * @param create_info @copybrief Instance::CreateInfo
   * @throws std::runtime_error Thrown if a required instance layer or extension is missing.
   */
  explicit Instance(const CreateInfo& create_info);

  /** @brief Gets the underlying Vulkan instance handle. */
  [[nodiscard]] vk::Instance operator*() const noexcept { return *instance_; }

private:
  vk::UniqueInstance instance_;
  vk::UniqueDebugUtilsMessengerEXT debug_utils_messenger_;
};

}  // namespace vktf

module :private;

namespace vktf {

namespace {

void ValidateInstanceLayers(const std::span<const char* const> required_layers) {
  const auto instance_layer_properties = vk::enumerateInstanceLayerProperties();
  const auto instance_layers = instance_layer_properties
                               | std::views::transform([](const auto& layer_properties) -> std::string_view {
                                   return layer_properties.layerName;
                                 })
                               | std::ranges::to<std::unordered_set>();

  for (const std::string_view required_layer : required_layers) {
    if (!instance_layers.contains(required_layer)) {
      throw std::runtime_error{std::format("Missing required instance layer {}", required_layer)};
    }
  }
}

void ValidateInstanceExtensions(const std::span<const char* const> required_extensions) {
  const auto instance_extension_properties = vk::enumerateInstanceExtensionProperties();
  const auto instance_extensions = instance_extension_properties
                                   | std::views::transform([](const auto& extension_properties) -> std::string_view {
                                       return extension_properties.extensionName;
                                     })
                                   | std::ranges::to<std::unordered_set>();

  for (const std::string_view required_extension : required_extensions) {
    if (!instance_extensions.contains(required_extension)) {
      throw std::runtime_error{std::format("Missing required instance extension {}", required_extension)};
    }
  }
}

vk::UniqueInstance CreateInstance(const Instance::CreateInfo& create_info) {
#if VULKAN_HPP_DISPATCH_LOADER_DYNAMIC == 1
  VULKAN_HPP_DEFAULT_DISPATCHER.init();
#endif

  const auto& [application_info, required_layers, required_extensions, log] = create_info;
  ValidateInstanceLayers(required_layers);
  ValidateInstanceExtensions(required_extensions);

  auto instance = vk::createInstanceUnique(
      vk::InstanceCreateInfo{.pApplicationInfo = &application_info,
                             .enabledLayerCount = static_cast<std::uint32_t>(required_layers.size()),
                             .ppEnabledLayerNames = required_layers.data(),
                             .enabledExtensionCount = static_cast<std::uint32_t>(required_extensions.size()),
                             .ppEnabledExtensionNames = required_extensions.data()});

#if VULKAN_HPP_DISPATCH_LOADER_DYNAMIC == 1
  VULKAN_HPP_DEFAULT_DISPATCHER.init(*instance);
#endif

  return instance;
}

Log::Severity GetLogSeverity(const vk::DebugUtilsMessageSeverityFlagBitsEXT message_severity) {
  switch (message_severity) {
    using enum vk::DebugUtilsMessageSeverityFlagBitsEXT;
    case eVerbose:
    case eInfo:
      return Log::Severity::kInfo;
    case eWarning:
      return Log::Severity::kWarning;
    case eError:
      return Log::Severity::kError;
    default:
      std::unreachable();
  }
}

VKAPI_ATTR vk::Bool32 VKAPI_CALL LogDebugUtilsMessage(const vk::DebugUtilsMessageSeverityFlagBitsEXT message_severity,
                                                      const vk::DebugUtilsMessageTypeFlagsEXT message_types,
                                                      const vk::DebugUtilsMessengerCallbackDataEXT* const callback_data,
                                                      void* const user_data) noexcept {
  auto& log = *static_cast<Log*>(user_data);
  const auto severity = GetLogSeverity(message_severity);
  auto line_proxy = log(severity);  // lock the log until the entire message is written

  line_proxy << std::format("Vulkan {} {}: {}\n{}",
                            vk::to_string(message_severity),
                            vk::to_string(message_types),
                            callback_data->pMessageIdName == nullptr ? "Unknown" : callback_data->pMessageIdName,
                            callback_data->pMessage);

  for (const auto& object : std::span{callback_data->pObjects, callback_data->objectCount}) {
    line_proxy << std::format("\n{} {} ({:#x})",
                              vk::to_string(object.objectType),
                              object.pObjectName == nullptr ? "Unnamed" : object.pObjectName,
                              object.objectHandle);
  }

  return vk::False;  // required by the Vulkan specification
}

vk::UniqueDebugUtilsMessengerEXT CreateDebugUtilsMessenger(const vk::Instance instance,
                                                           const std::span<const char* const> required_extensions,
                                                           Log& log) {
  using enum vk::DebugUtilsMessageSeverityFlagBitsEXT;
  using enum vk::DebugUtilsMessageTypeFlagBitsEXT;

  // compare extension names using std::string_view to match by value rather than char* address
  return std::ranges::contains(required_extensions, std::string_view{vk::EXTDebugUtilsExtensionName})
             ? instance.createDebugUtilsMessengerEXTUnique(
                   vk::DebugUtilsMessengerCreateInfoEXT{.messageSeverity = eInfo | eWarning | eError,
                                                        .messageType = eValidation | ePerformance,
                                                        .pfnUserCallback = LogDebugUtilsMessage,
                                                        .pUserData = &log})
             : vk::UniqueDebugUtilsMessengerEXT{};
}

}  // namespace

Instance::Instance(const CreateInfo& create_info)
    : instance_{CreateInstance(create_info)},
      debug_utils_messenger_{CreateDebugUtilsMessenger(*instance_, create_info.required_extensions, create_info.log)} {}

}  // namespace vktf
