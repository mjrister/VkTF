#include <utility>

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>

import bounding_box;

namespace {

constexpr auto kEpsilon = 1.0e-6f;
constexpr auto kRootTwo = glm::root_two<float>();
constexpr glm::mat4 kIdentity{1.0f};
constexpr glm::vec3 kZAxis{0.0f, 0.0f, 1.0f};
constexpr glm::vec3 kMin{1.0f};
constexpr glm::vec3 kMax{3.0f, 5.0f, 7.0f};
constexpr vktf::BoundingBox kBoundingBox{kMin, kMax};

void ExpectNearEqual(const glm::vec3 lhs, const glm::vec3 rhs) {
  EXPECT_NEAR(lhs.x, rhs.x, kEpsilon);
  EXPECT_NEAR(lhs.y, rhs.y, kEpsilon);
  EXPECT_NEAR(lhs.z, rhs.z, kEpsilon);
}

void ExpectNearEqual(const vktf::BoundingBox& lhs, const vktf::BoundingBox& rhs) {
  ExpectNearEqual(lhs.min(), rhs.min());
  ExpectNearEqual(lhs.max(), rhs.max());
}

TEST(BoundingBoxTest, IsCreatedWithGivenMinAndMax) {
  static_assert(kBoundingBox.min() == kMin);
  static_assert(kBoundingBox.max() == kMax);
}

TEST(BoundingBoxTest, IsCreatedWithEqualMinAndMax) {
  static constexpr vktf::BoundingBox kFlatBoundingBox{kMin, kMin};
  static_assert(kFlatBoundingBox.min() == kMin);
  static_assert(kFlatBoundingBox.max() == kMin);
}

TEST(BoundingBoxTest, HasCenterAtMidpointBetweenMinAndMax) {
  static_assert(kBoundingBox.center() == glm::vec3{2.0f, 3.0f, 4.0f});
}

TEST(BoundingBoxTest, HasExtentFromCenterToMax) { static_assert(kBoundingBox.extent() == glm::vec3{1.0f, 2.0f, 3.0f}); }

TEST(BoundingBoxTest, HasSizeFromMinToMax) { static_assert(kBoundingBox.size() == glm::vec3{2.0f, 4.0f, 6.0f}); }

TEST(BoundingBoxTest, IsTransformedByTranslation) {
  const auto translation = glm::translate(kIdentity, glm::vec3{-10.0f});
  const auto actual = vktf::Transform(kBoundingBox, translation);
  static constexpr vktf::BoundingBox kExpected{glm::vec3{-9.0f, -9.0f, -9.0f}, glm::vec3{-7.0f, -5.0f, -3.0f}};
  ExpectNearEqual(actual, kExpected);
}

TEST(BoundingBoxTest, IsTransformedByRightAngleRotation) {
  const auto rotation = glm::rotate(kIdentity, glm::half_pi<float>(), kZAxis);
  const auto actual = vktf::Transform(kBoundingBox, rotation);
  static constexpr vktf::BoundingBox kExpected{glm::vec3{-5.0f, 1.0f, 1.0f}, glm::vec3{-1.0f, 3.0f, 7.0f}};
  ExpectNearEqual(actual, kExpected);
}

TEST(BoundingBoxTest, IsTransformedByDiagonalRotation) {
  const auto rotation = glm::rotate(kIdentity, glm::quarter_pi<float>(), kZAxis);
  const auto actual = vktf::Transform(vktf::BoundingBox{glm::vec3{-1.0f}, glm::vec3{1.0f}}, rotation);
  static constexpr vktf::BoundingBox kExpected{glm::vec3{-kRootTwo, -kRootTwo, -1.0f},
                                               glm::vec3{kRootTwo, kRootTwo, 1.0f}};
  ExpectNearEqual(actual, kExpected);
}

TEST(BoundingBoxTest, IsTransformedByNegativeScale) {
  const auto scale = glm::scale(kIdentity, glm::vec3{-2.0f});
  const auto actual = vktf::Transform(kBoundingBox, scale);
  static constexpr vktf::BoundingBox kExpected{glm::vec3{-6.0f, -10.0f, -14.0f}, glm::vec3{-2.0f, -2.0f, -2.0f}};
  ExpectNearEqual(actual, kExpected);
}

TEST(BoundingBoxTest, HasUnionThatEnclosesBothBoundingBoxes) {
  static constexpr vktf::BoundingBox kLhs{glm::vec3{-4.0f, -2.0f, -4.0f}, glm::vec3{-2.0f, -1.0f, -1.0f}};
  static constexpr vktf::BoundingBox kRhs{glm::vec3{-3.0f, -4.0f, -3.0f}, glm::vec3{-1.0f, -3.0f, -2.0f}};
  static constexpr auto kUnion = vktf::Union(kLhs, kRhs);
  static_assert(kUnion.min() == glm::vec3{-4.0f});
  static_assert(kUnion.max() == glm::vec3{-1.0f});
}

TEST(BoundingBoxDeathTest, AssertsWhenMinIsGreaterThanMax) {
  EXPECT_DEBUG_DEATH((std::ignore = vktf::BoundingBox{glm::vec3{kMax.x + 1.0f, kMin.y, kMin.z}, kMax}), "");
  EXPECT_DEBUG_DEATH((std::ignore = vktf::BoundingBox{glm::vec3{kMin.x, kMax.y + 1.0f, kMin.z}, kMax}), "");
  EXPECT_DEBUG_DEATH((std::ignore = vktf::BoundingBox{glm::vec3{kMin.x, kMin.y, kMax.z + 1.0f}, kMax}), "");
}

}  // namespace
