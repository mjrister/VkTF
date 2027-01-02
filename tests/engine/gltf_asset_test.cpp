#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <tuple>
#include <variant>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <vulkan/vulkan.hpp>

import gltf_asset;
import log;

namespace {

// the first buffer contains the floats 1 through 12 and the second contains indices 2, 0, and 1 encoded as base64
constexpr std::string_view kMeshJson = R"({
  "asset": { "version": "2.0" },
  "buffers": [
    {
      "byteLength": 48,
      "uri": "data:application/octet-stream;base64,AACAPwAAAEAAAEBAAACAQAAAoEAAAMBAAADgQAAAAEEAABBBAAAgQQAAMEEAAEBB"
    },
    { "byteLength": 6, "uri": "data:application/octet-stream;base64,AgAAAAEA" }
  ],
  "bufferViews": [
    { "buffer": 0, "byteLength": 36 },
    { "buffer": 0, "byteOffset": 12, "byteLength": 36 },
    { "buffer": 0, "byteLength": 48 },
    { "buffer": 0, "byteOffset": 24, "byteLength": 24 },
    { "buffer": 1, "byteLength": 6 }
  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [1, 2, 3], "max": [7, 8, 9] },
    { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
    { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4" },
    { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2" },
    { "bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR" }
  ],
  "meshes": [{
    "primitives": [{
      "attributes": { "POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3 },
      "indices": 4
    }]
  }]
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

constexpr std::string_view kMissingPositionBoundsJson = R"({
  "asset": { "version": "2.0" },
  "accessors": [{ "componentType": 5126, "count": 3, "type": "VEC3" }],
  "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
})";

constexpr std::string_view kMaterialJson = R"({
  "asset": { "version": "2.0" },
  "textures": [{ "name": "base_color" }, { "name": "metallic_roughness" }, { "name": "normal" }],
  "materials": [{
    "pbrMetallicRoughness": {
      "baseColorFactor": [0.125, 0.25, 0.5, 1.0],
      "baseColorTexture": { "index": 0 },
      "metallicFactor": 0.25,
      "roughnessFactor": 0.75,
      "metallicRoughnessTexture": { "index": 1 }
    },
    "normalTexture": { "index": 2, "scale": 0.5 }
  }]
})";

// the sampler uses nearest magnification, nearest-mipmap-linear minification, clamp-to-edge, and mirrored-repeat
constexpr std::string_view kSamplerJson = R"({
  "asset": { "version": "2.0" },
  "samplers": [{ "magFilter": 9728, "minFilter": 9986, "wrapS": 33071, "wrapT": 33648 }],
  "textures": [{ "sampler": 0 }]
})";

constexpr std::string_view kDefaultSamplerJson = R"({
  "asset": { "version": "2.0" },
  "textures": [{}]
})";

// a texture can provide both a KTX image and a PNG or JPEG image for loaders that do not support KTX
constexpr std::string_view kKtxAndPngImageJson = R"({
  "asset": { "version": "2.0" },
  "extensionsUsed": ["KHR_texture_basisu"],
  "images": [{ "uri": "image.png" }, { "uri": "image.ktx2" }],
  "textures": [{ "source": 0, "extensions": { "KHR_texture_basisu": { "source": 1 } } }]
})";

constexpr std::string_view kLightJson = R"({
  "asset": { "version": "2.0" },
  "extensionsUsed": ["KHR_lights_punctual"],
  "extensions": { "KHR_lights_punctual": { "lights": [{ "type": "point", "color": [0.25, 0.5, 0.75] }] } },
  "nodes": [{ "extensions": { "KHR_lights_punctual": { "light": 0 } } }]
})";

// the child node is defined before its parent
constexpr std::string_view kNodeHierarchyJson = R"({
  "asset": { "version": "2.0" },
  "nodes": [
    { "name": "child", "translation": [1, 2, 3] },
    { "name": "parent", "children": [0] }
  ],
  "scenes": [{ "name": "empty" }, { "name": "default", "nodes": [1] }],
  "scene": 1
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

TEST_F(GltfAssetTest, LoadsVertexAttributes) {
  const auto gltf_asset = Load(kMeshJson);
  ASSERT_EQ(gltf_asset.meshes.size(), 1);

  const auto& primitives = gltf_asset.meshes.front()->primitives;
  ASSERT_EQ(primitives.size(), 1);

  const auto& [position, normal, tangent, texcoord_0] = primitives.front().attributes;
  EXPECT_EQ(position.data,
            (std::vector{glm::vec3{1.0f, 2.0f, 3.0f}, glm::vec3{4.0f, 5.0f, 6.0f}, glm::vec3{7.0f, 8.0f, 9.0f}}));
  EXPECT_EQ(position.bounding_box.min(), (glm::vec3{1.0f, 2.0f, 3.0f}));
  EXPECT_EQ(position.bounding_box.max(), (glm::vec3{7.0f, 8.0f, 9.0f}));
  EXPECT_EQ(normal.data,
            (std::vector{glm::vec3{4.0f, 5.0f, 6.0f}, glm::vec3{7.0f, 8.0f, 9.0f}, glm::vec3{10.0f, 11.0f, 12.0f}}));
  EXPECT_EQ(tangent.data,
            (std::vector{glm::vec4{1.0f, 2.0f, 3.0f, 4.0f},
                         glm::vec4{5.0f, 6.0f, 7.0f, 8.0f},
                         glm::vec4{9.0f, 10.0f, 11.0f, 12.0f}}));
  EXPECT_EQ(texcoord_0.data, (std::vector{glm::vec2{7.0f, 8.0f}, glm::vec2{9.0f, 10.0f}, glm::vec2{11.0f, 12.0f}}));
}

TEST_F(GltfAssetTest, LoadsIndices) {
  const auto gltf_asset = Load(kMeshJson);
  ASSERT_EQ(gltf_asset.meshes.size(), 1);

  const auto& primitives = gltf_asset.meshes.front()->primitives;
  ASSERT_EQ(primitives.size(), 1);

  const auto& indices = primitives.front().indices;
  ASSERT_TRUE(indices.has_value());
  ASSERT_TRUE(std::holds_alternative<std::vector<std::uint16_t>>(*indices));
  EXPECT_EQ(std::get<std::vector<std::uint16_t>>(*indices), (std::vector<std::uint16_t>{2, 0, 1}));
}

TEST_F(GltfAssetTest, LoadsMaterial) {
  const auto gltf_asset = Load(kMaterialJson);
  ASSERT_EQ(gltf_asset.materials.size(), 1);

  const auto& material = *gltf_asset.materials.front();
  ASSERT_NE(material.normal_texture, nullptr);
  EXPECT_EQ(material.normal_texture->name, "normal");
  EXPECT_EQ(material.normal_scale, 0.5f);

  const auto& pbr_metallic_roughness = material.pbr_metallic_roughness;
  ASSERT_TRUE(pbr_metallic_roughness.has_value());
  EXPECT_EQ(pbr_metallic_roughness->base_color_factor, (glm::vec4{0.125f, 0.25f, 0.5f, 1.0f}));
  EXPECT_EQ(pbr_metallic_roughness->metallic_factor, 0.25f);
  EXPECT_EQ(pbr_metallic_roughness->roughness_factor, 0.75f);

  ASSERT_NE(pbr_metallic_roughness->base_color_texture, nullptr);
  EXPECT_EQ(pbr_metallic_roughness->base_color_texture->name, "base_color");

  ASSERT_NE(pbr_metallic_roughness->metallic_roughness_texture, nullptr);
  EXPECT_EQ(pbr_metallic_roughness->metallic_roughness_texture->name, "metallic_roughness");
}

TEST_F(GltfAssetTest, LoadsSampler) {
  const auto gltf_asset = Load(kSamplerJson);
  ASSERT_EQ(gltf_asset.textures.size(), 1);

  const auto* const sampler = gltf_asset.textures.front()->sampler;
  ASSERT_NE(sampler, nullptr);
  EXPECT_EQ(sampler->mag_filter, vk::Filter::eNearest);
  EXPECT_EQ(sampler->min_filter, vk::Filter::eNearest);
  EXPECT_EQ(sampler->mipmap_mode, vk::SamplerMipmapMode::eLinear);
  EXPECT_EQ(sampler->address_mode_u, vk::SamplerAddressMode::eClampToEdge);
  EXPECT_EQ(sampler->address_mode_v, vk::SamplerAddressMode::eMirroredRepeat);
}

TEST_F(GltfAssetTest, LoadsDefaultSamplerWhenUnspecified) {
  const auto gltf_asset = Load(kDefaultSamplerJson);
  ASSERT_EQ(gltf_asset.textures.size(), 1);
  ASSERT_EQ(gltf_asset.samplers.size(), 1);

  const auto* const sampler = gltf_asset.textures.front()->sampler;
  ASSERT_EQ(sampler, gltf_asset.samplers.front().get());
  EXPECT_EQ(sampler->address_mode_u, vk::SamplerAddressMode::eRepeat);
  EXPECT_EQ(sampler->address_mode_v, vk::SamplerAddressMode::eRepeat);
}

TEST_F(GltfAssetTest, LoadsKtxImageWhenPresent) {
  const auto gltf_asset = Load(kKtxAndPngImageJson);
  ASSERT_EQ(gltf_asset.textures.size(), 1);
  EXPECT_EQ(gltf_asset.textures.front()->filepath, gltf_filepath_.parent_path() / "image.ktx2");
}

TEST_F(GltfAssetTest, LoadsLight) {
  const auto gltf_asset = Load(kLightJson);
  ASSERT_EQ(gltf_asset.nodes.size(), 1);

  const auto* const light = gltf_asset.nodes.front()->light;
  ASSERT_NE(light, nullptr);
  EXPECT_EQ(light->type, vktf::gltf::Light::Type::kPoint);
  EXPECT_EQ(light->color, (glm::vec3{0.25f, 0.5f, 0.75f}));
}

TEST_F(GltfAssetTest, LoadsNodeHierarchy) {
  const auto gltf_asset = Load(kNodeHierarchyJson);
  ASSERT_NE(gltf_asset.default_scene, nullptr);
  ASSERT_EQ(gltf_asset.default_scene->root_nodes.size(), 1);

  const auto& parent_node = *gltf_asset.default_scene->root_nodes.front();
  EXPECT_EQ(parent_node.name, "parent");
  EXPECT_EQ(parent_node.local_transform, glm::mat4{1.0f});
  ASSERT_EQ(parent_node.children.size(), 1);

  const auto& child_node = *parent_node.children.front();
  EXPECT_EQ(child_node.name, "child");
  EXPECT_EQ(child_node.local_transform, glm::translate(glm::mat4{1.0f}, glm::vec3{1.0f, 2.0f, 3.0f}));
}

TEST_F(GltfAssetTest, ThrowsWhenFileDoesNotExist) {
  EXPECT_THROW((std::ignore = vktf::gltf::Load(gltf_filepath_, log_)), std::runtime_error);
}

TEST_F(GltfAssetTest, ThrowsWhenIndexIsOutOfRange) {
  EXPECT_THROW((std::ignore = Load(kOutOfRangeIndexJson)), std::runtime_error);
}

TEST_F(GltfAssetTest, ThrowsWhenPositionBoundsAreMissing) {
  EXPECT_THROW((std::ignore = Load(kMissingPositionBoundsJson)), std::runtime_error);
}

}  // namespace
