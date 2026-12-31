#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <tuple>
#include <vector>

#include <glm/glm.hpp>
#include <gtest/gtest.h>

import gltf_asset;
import log;

namespace {

// the buffer contains vertex positions (1, 2, 3), (4, 5, 6), and (7, 8, 9) encoded as base64
constexpr std::string_view kTriangleJson = R"({
  "asset": { "version": "2.0" },
  "buffers": [{
    "byteLength": 36,
    "uri": "data:application/octet-stream;base64,AACAPwAAAEAAAEBAAACAQAAAoEAAAMBAAADgQAAAAEEAABBB"
  }],
  "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
  "accessors": [{
    "bufferView": 0,
    "componentType": 5126,
    "count": 3,
    "type": "VEC3",
    "min": [1, 2, 3],
    "max": [7, 8, 9]
  }],
  "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
})";

// the buffer contains indices 0, 1, and 3 encoded as base64, but the last vertex index is 2
constexpr std::string_view kOutOfRangeIndexJson = R"({
  "asset": { "version": "2.0" },
  "buffers": [{ "byteLength": 3, "uri": "data:application/octet-stream;base64,AAED" }],
  "bufferViews": [{ "buffer": 0, "byteLength": 3 }],
  "accessors": [
    { "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [0, 0, 0] },
    { "bufferView": 0, "componentType": 5121, "count": 3, "type": "SCALAR" }
  ],
  "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }]
})";

std::filesystem::path GetGltfFilepath() {
  const auto* const test_info = testing::UnitTest::GetInstance()->current_test_info();
  const auto filename = std::format("{}.{}.gltf", test_info->test_suite_name(), test_info->name());
  return std::filesystem::temp_directory_path() / filename;
}

class GltfAssetTest : public testing::Test {
protected:
  ~GltfAssetTest() noexcept override {
    std::error_code error_code;  // avoid throwing from noexcept destructor
    std::filesystem::remove(gltf_filepath_, error_code);
  }

  vktf::gltf::Asset Load(const std::string_view gltf_json) {
    std::ofstream{gltf_filepath_} << gltf_json;
    return vktf::gltf::Load(gltf_filepath_, log_);
  }

  std::filesystem::path gltf_filepath_ = GetGltfFilepath();
  std::ostringstream info_ostream_;
  std::ostringstream warning_ostream_;
  std::ostringstream error_ostream_;
  vktf::Log log_{info_ostream_, warning_ostream_, error_ostream_};
};

TEST_F(GltfAssetTest, LoadsVertexPositions) {
  const auto gltf_asset = Load(kTriangleJson);
  ASSERT_EQ(gltf_asset.meshes.size(), 1);

  const auto& primitives = gltf_asset.meshes.front()->primitives;
  ASSERT_EQ(primitives.size(), 1);

  const auto& positions = primitives.front().attributes.position.data;
  EXPECT_EQ(positions,
            (std::vector{glm::vec3{1.0f, 2.0f, 3.0f}, glm::vec3{4.0f, 5.0f, 6.0f}, glm::vec3{7.0f, 8.0f, 9.0f}}));
}

TEST_F(GltfAssetTest, ThrowsWhenIndexIsOutOfRange) {
  EXPECT_THROW((std::ignore = Load(kOutOfRangeIndexJson)), std::runtime_error);
}

}  // namespace
