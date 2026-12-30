#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>
#include <ktx.h>
#include <vulkan/vulkan.hpp>

import ktx_texture;
import log;

namespace {

enum class Encoding : std::uint8_t { kNone, kEtc1s, kUastc };

void Check(const ktx_error_code_e ktx_error_code) {
  if (ktx_error_code != KTX_SUCCESS) {
    throw std::runtime_error{ktxErrorString(ktx_error_code)};
  }
}

vktf::ktx::UniqueKtxTexture2 CreateKtxTexture(const vk::Format format,
                                              const std::uint32_t width,
                                              const std::uint32_t height,
                                              const std::uint32_t mip_levels) {
  vktf::ktx::UniqueKtxTexture2 ktx_texture2{nullptr, ktxTexture2_Destroy};
  const ktxTextureCreateInfo ktx_texture_create_info{.vkFormat = static_cast<ktx_uint32_t>(format),
                                                     .baseWidth = width,
                                                     .baseHeight = height,
                                                     .baseDepth = 1,
                                                     .numDimensions = 2,
                                                     .numLevels = mip_levels,
                                                     .numLayers = 1,
                                                     .numFaces = 1};
  Check(ktxTexture2_Create(&ktx_texture_create_info, KTX_TEXTURE_CREATE_ALLOC_STORAGE, std::out_ptr(ktx_texture2)));

  // fill texture with non-opaque alpha values to avoid conversion from RGBA to RGB when encoded with Basis Universal
  static constexpr ktx_uint8_t kChannelValue = 128;
  std::ranges::fill(std::span{ktx_texture2->pData, ktx_texture2->dataSize}, kChannelValue);

  return ktx_texture2;
}

std::filesystem::path GetKtxFilepath() {
  const auto* const test_info = testing::UnitTest::GetInstance()->current_test_info();
  auto filename = std::format("{}.{}.ktx2", test_info->test_suite_name(), test_info->name());
  std::ranges::replace(filename, '/', '.');  // parameterized test names contain path separators
  return std::filesystem::temp_directory_path() / filename;
}

class KtxTextureTest : public testing::Test {
protected:
  ~KtxTextureTest() noexcept override {
    std::error_code error_code;  // avoid throwing from noexcept destructor
    std::filesystem::remove(ktx_filepath_, error_code);
  }

  void WriteKtxFile(const Encoding encoding, const vk::Format format) const {
    const auto ktx_texture2 = CreateKtxTexture(format, 4, 4, 1);
    if (encoding != Encoding::kNone) {
      ktxBasisParams ktx_basis_params{
          .structSize = sizeof(ktxBasisParams),
          .uastc = encoding == Encoding::kUastc  // encodes to ETC1S if false
      };
      Check(ktxTexture2_CompressBasisEx(ktx_texture2.get(), &ktx_basis_params));
    }
    Check(ktxTexture2_WriteToNamedFile(ktx_texture2.get(), ktx_filepath_.string().c_str()));
  }

  vktf::ktx::UniqueKtxTexture2 LoadKtxFile(const vk::PhysicalDeviceFeatures& features = {}) {
    return vktf::ktx::Load(ktx_filepath_, features, log_);
  }

  std::filesystem::path ktx_filepath_ = GetKtxFilepath();
  std::ostringstream info_ostream_;
  std::ostringstream warning_ostream_;
  std::ostringstream error_ostream_;
  vktf::Log log_{info_ostream_, warning_ostream_, error_ostream_};
};

TEST_F(KtxTextureTest, GetsBufferImageCopiesForEachMipLevel) {
  const auto ktx_texture2 = CreateKtxTexture(vk::Format::eR8G8B8A8Srgb, 16, 8, 5);

  std::vector<std::uint32_t> mip_levels;
  std::vector<vk::DeviceSize> buffer_offsets;
  std::vector<std::uint32_t> widths;
  std::vector<std::uint32_t> heights;
  for (const auto& buffer_image_copy : vktf::ktx::GetBufferImageCopies(*ktx_texture2)) {
    mip_levels.push_back(buffer_image_copy.imageSubresource.mipLevel);
    buffer_offsets.push_back(buffer_image_copy.bufferOffset);
    widths.push_back(buffer_image_copy.imageExtent.width);
    heights.push_back(buffer_image_copy.imageExtent.height);
  }

  EXPECT_EQ(mip_levels, (std::vector{0u, 1u, 2u, 3u, 4u}));
  EXPECT_EQ(buffer_offsets, (std::vector<vk::DeviceSize>{172, 44, 12, 4, 0}));  // mip levels are stored smallest first
  EXPECT_EQ(widths, (std::vector{16u, 8u, 4u, 2u, 1u}));
  EXPECT_EQ(heights, (std::vector{8u, 4u, 2u, 1u, 1u}));
}

TEST_F(KtxTextureTest, LogsWarningWhenDecompressing) {
  WriteKtxFile(Encoding::kEtc1s, vk::Format::eR8G8B8Srgb);
  LoadKtxFile();
  EXPECT_EQ(info_ostream_.tellp(), 0);
  EXPECT_NE(warning_ostream_.tellp(), 0);
  EXPECT_EQ(error_ostream_.tellp(), 0);
}

TEST_F(KtxTextureTest, ThrowsWhenFileDoesNotExist) { EXPECT_THROW(LoadKtxFile(), std::runtime_error); }

TEST_F(KtxTextureTest, ThrowsWhenNotBasisUniversalEncoded) {
  WriteKtxFile(Encoding::kNone, vk::Format::eR8G8B8Srgb);
  EXPECT_THROW(LoadKtxFile(), std::runtime_error);
}

struct KtxTextureTranscodeTestParam {
  std::string_view name;
  Encoding encoding;
  vk::Format format;
  vk::PhysicalDeviceFeatures features;
  vk::Format expected_format;
};

constexpr vk::PhysicalDeviceFeatures kAll{.textureCompressionETC2 = vk::True,
                                          .textureCompressionASTC_LDR = vk::True,
                                          .textureCompressionBC = vk::True};
constexpr vk::PhysicalDeviceFeatures kAstcAndBc{.textureCompressionASTC_LDR = vk::True,
                                                .textureCompressionBC = vk::True};
constexpr vk::PhysicalDeviceFeatures kEtc2AndBc{.textureCompressionETC2 = vk::True, .textureCompressionBC = vk::True};
constexpr vk::PhysicalDeviceFeatures kAstc{.textureCompressionASTC_LDR = vk::True};
constexpr vk::PhysicalDeviceFeatures kEtc2{.textureCompressionETC2 = vk::True};

constexpr auto kTranscodeTestParams = std::to_array<KtxTextureTranscodeTestParam>({
    {"Etc1sRgbWithAllFeatures", Encoding::kEtc1s, vk::Format::eR8G8B8Srgb, kAll, vk::Format::eEtc2R8G8B8SrgbBlock},
    {"Etc1sRgbaWithAllFeatures", Encoding::kEtc1s, vk::Format::eR8G8B8A8Srgb, kAll, vk::Format::eEtc2R8G8B8A8SrgbBlock},
    {"Etc1sRgbWithoutEtc2", Encoding::kEtc1s, vk::Format::eR8G8B8Srgb, kAstcAndBc, vk::Format::eBc7SrgbBlock},
    {"Etc1sRgbWithAstcOnly", Encoding::kEtc1s, vk::Format::eR8G8B8Srgb, kAstc, vk::Format::eR8G8B8A8Srgb},
    {"UastcRgbWithAllFeatures", Encoding::kUastc, vk::Format::eR8G8B8Srgb, kAll, vk::Format::eAstc4x4SrgbBlock},
    {"UastcRgbWithoutAstc", Encoding::kUastc, vk::Format::eR8G8B8Srgb, kEtc2AndBc, vk::Format::eBc7SrgbBlock},
    {"UastcRgbWithEtc2Only", Encoding::kUastc, vk::Format::eR8G8B8Srgb, kEtc2, vk::Format::eEtc2R8G8B8SrgbBlock},
    {"UastcRgbaWithEtc2Only", Encoding::kUastc, vk::Format::eR8G8B8A8Srgb, kEtc2, vk::Format::eEtc2R8G8B8A8SrgbBlock},
});

class KtxTextureTranscodeTest : public KtxTextureTest,
                                public testing::WithParamInterface<KtxTextureTranscodeTestParam> {};

TEST_P(KtxTextureTranscodeTest, SelectsBestSupportedFormat) {
  const auto& [_, encoding, format, features, expected_format] = GetParam();
  WriteKtxFile(encoding, format);

  const auto ktx_texture2 = LoadKtxFile(features);
  const auto actual_format = static_cast<vk::Format>(ktx_texture2->vkFormat);
  EXPECT_EQ(actual_format, expected_format);
}

INSTANTIATE_TEST_SUITE_P(,
                         KtxTextureTranscodeTest,
                         testing::ValuesIn(kTranscodeTestParams),
                         [](const auto& param_info) { return std::string{param_info.param.name}; });

}  // namespace
