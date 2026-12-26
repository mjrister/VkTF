module;

#include <algorithm>
#include <filesystem>
#include <format>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <vector>

#include <ktx.h>
#include <vulkan/vulkan.hpp>

export module ktx_texture;

import log;

namespace vktf::ktx {

/** @brief A type alias for a @c unique_ptr that manages the lifetime of a @c ktxTexture2. */
export using UniqueKtxTexture2 = std::unique_ptr<ktxTexture2, decltype(&ktxTexture2_Destroy)>;

/**
 * @brief Loads a Khronos Texture (KTX) 2.0 texture.
 * @details This function supports loading KTX textures with Basis Universal supercompression which are transcoded to
 *          the best available image format (e.g., BC7, ASTC4x4) based on physical device characteristics at runtime.
 * @param ktx_filepath The filepath of the KTX texture to load.
 * @param physical_device_features The physical device features for determining the best available transcode target.
 * @param log The log for writing messages when loading a KTX texture.
 * @return The loaded KTX texture transcoded to the best available image format if necessary.
 * @throws std::runtime_error Thrown if the KTX texture at @p ktx_filepath fails to load or is unsupported.
 * @see https://github.khronos.org/KTX-Software/libktx/index.html libktx
 */
export [[nodiscard]] UniqueKtxTexture2 Load(const std::filesystem::path& ktx_filepath,
                                            const vk::PhysicalDeviceFeatures& physical_device_features,
                                            Log& log);

/**
 * @brief Gets the buffer image copies for a KTX texture.
 * @details This function gets image copy subregions for mipmap images in a KTX texture for use in copying data from a
 *          host-visible buffer to a device-local image.
 * @param ktx_texture2 The KTX texture for getting the buffer image copies.
 * @return A vector of buffer image copies corresponding to each mipmap in the KTX texture in descending order by size.
 */
export [[nodiscard]] std::vector<vk::BufferImageCopy> GetBufferImageCopies(const ktxTexture2& ktx_texture2);

}  // namespace vktf::ktx

module :private;

namespace vktf::ktx {

namespace {

using Severity = Log::Severity;

ktx_transcode_fmt_e SelectKtxTranscodeFormat(ktxTexture2& ktx_texture2,
                                             const vk::PhysicalDeviceFeatures& physical_device_features) {
  const auto components = ktxTexture2_GetNumComponents(&ktx_texture2);
  if (components != 3 && components != 4) {  // TODO: add support for single and dual channel images
    throw std::runtime_error{std::format("Unsupported image format with {} components", components)};
  }

  const auto has_etc2_support = physical_device_features.textureCompressionETC2 == vk::True;
  const auto has_bc_support = physical_device_features.textureCompressionBC == vk::True;
  const auto has_astc_support = physical_device_features.textureCompressionASTC_LDR == vk::True;

  // format selection based on https://github.com/KhronosGroup/3D-Formats-Guidelines/blob/main/KTXDeveloperGuide.md
  switch (const auto has_alpha = components == 4; ktxTexture2_GetColorModel_e(&ktx_texture2)) {
    case KHR_DF_MODEL_ETC1S:
      if (has_etc2_support) return has_alpha ? KTX_TTF_ETC2_RGBA : KTX_TTF_ETC1_RGB;
      if (has_bc_support) return KTX_TTF_BC7_RGBA;
      break;
    case KHR_DF_MODEL_UASTC:  // TODO: transcode to RGBA32 instead of ETC for non-color textures to avoid quality loss
      if (has_astc_support) return KTX_TTF_ASTC_4x4_RGBA;
      if (has_bc_support) return KTX_TTF_BC7_RGBA;
      if (has_etc2_support) return has_alpha ? KTX_TTF_ETC2_RGBA : KTX_TTF_ETC1_RGB;
      break;
    default:
      std::unreachable();  // basis universal only supports ETC1S/UASTC transmission formats
  }

  return KTX_TTF_RGBA32;
}

}  // namespace

UniqueKtxTexture2 Load(const std::filesystem::path& ktx_filepath,
                       const vk::PhysicalDeviceFeatures& physical_device_features,
                       Log& log) {
  UniqueKtxTexture2 ktx_texture2{nullptr, ktxTexture2_Destroy};

  if (const auto ktx_error_code = ktxTexture2_CreateFromNamedFile(ktx_filepath.string().c_str(),
                                                                  KTX_TEXTURE_CREATE_CHECK_GLTF_BASISU_BIT,
                                                                  std::out_ptr(ktx_texture2));
      ktx_error_code != KTX_SUCCESS) {
    throw std::runtime_error{std::format("Failed to create KTX texture for {} with error {}",
                                         ktx_filepath.string(),
                                         ktxErrorString(ktx_error_code))};
  }

  if (ktxTexture2_NeedsTranscoding(ktx_texture2.get())) {
    const auto ktx_transcode_format = SelectKtxTranscodeFormat(*ktx_texture2, physical_device_features);
    if (ktx_transcode_format == KTX_TTF_RGBA32) {
      log(Severity::kWarning) << std::format("No suitable texture compression for {}; decompressing to {}",
                                             ktx_filepath.string(),
                                             ktxTranscodeFormatString(KTX_TTF_RGBA32));
    }
    if (const auto ktx_error_code = ktxTexture2_TranscodeBasis(ktx_texture2.get(), ktx_transcode_format, 0);
        ktx_error_code != KTX_SUCCESS) {
      throw std::runtime_error{std::format("Failed to transcode {} to {} with error {}",
                                           ktx_filepath.string(),
                                           ktxTranscodeFormatString(ktx_transcode_format),
                                           ktxErrorString(ktx_error_code))};
    }
  }

  return ktx_texture2;
}

std::vector<vk::BufferImageCopy> GetBufferImageCopies(const ktxTexture2& ktx_texture2) {
  return std::views::iota(0u, ktx_texture2.numLevels)
         // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): libktx only reads from the texture here
         | std::views::transform([ktx_texture = const_cast<ktxTexture2*>(&ktx_texture2)](const auto mip_level) {
             ktx_size_t image_offset = 0;
             if (const auto ktx_error_code = ktxTexture2_GetImageOffset(ktx_texture, mip_level, 0, 0, &image_offset);
                 ktx_error_code != KTX_SUCCESS) {
               throw std::runtime_error{std::format("Failed to get image offset for mip level {} with error {}",
                                                    mip_level,
                                                    ktxErrorString(ktx_error_code))};
             }
             return vk::BufferImageCopy{
                 .bufferOffset = static_cast<vk::DeviceSize>(image_offset),
                 .imageSubresource = vk::ImageSubresourceLayers{.aspectMask = vk::ImageAspectFlagBits::eColor,
                                                                .mipLevel = mip_level,
                                                                .layerCount = 1},
                 .imageExtent = vk::Extent3D{.width = std::max(ktx_texture->baseWidth >> mip_level, 1u),
                                             .height = std::max(ktx_texture->baseHeight >> mip_level, 1u),
                                             .depth = 1}};
           })
         | std::ranges::to<std::vector>();
}

}  // namespace vktf::ktx
