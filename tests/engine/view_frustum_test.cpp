#include <tuple>

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>

import bounding_box;
import view_frustum;

namespace {

constexpr auto kFieldOfViewY = glm::half_pi<float>();  // half the view height equals the distance from the camera
constexpr auto kAspectRatio = 1.0f;
constexpr auto kZNear = 1.0f;
constexpr auto kZFar = 10.0f;

class ViewFrustumTest : public testing::Test {
protected:
  glm::mat4 projection_transform_ = glm::perspective(kFieldOfViewY, kAspectRatio, kZNear, kZFar);
  vktf::ViewFrustum view_frustum_{projection_transform_};
};

vktf::BoundingBox CreateBoundingBox(const glm::vec3 center) {
  static constexpr glm::vec3 kExtent{0.1f};
  return vktf::BoundingBox{center - kExtent, center + kExtent};
}

TEST_F(ViewFrustumTest, IntersectsBoundingBoxInside) {
  EXPECT_TRUE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{0.0f, 0.0f, -5.0f})));
}

TEST_F(ViewFrustumTest, IntersectsBoundingBoxCrossingPlane) {
  // center side bounding boxes just outside the view frustum so that only part of each box is inside
  EXPECT_TRUE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{-5.1f, 0.0f, -5.0f})));   // left
  EXPECT_TRUE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{5.1f, 0.0f, -5.0f})));    // right
  EXPECT_TRUE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{0.0f, 5.1f, -5.0f})));    // top
  EXPECT_TRUE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{0.0f, -5.1f, -5.0f})));   // bottom
  EXPECT_TRUE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{0.0f, 0.0f, -kZNear})));  // near
  EXPECT_TRUE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{0.0f, 0.0f, -kZFar})));   // far
}

TEST_F(ViewFrustumTest, IntersectsEnclosingBoundingBox) {
  EXPECT_TRUE(view_frustum_.Intersects(vktf::BoundingBox{glm::vec3{-20.0f}, glm::vec3{20.0f}}));
}

TEST_F(ViewFrustumTest, DoesNotIntersectBoundingBoxOutsidePlane) {
  EXPECT_FALSE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{-6.0f, 0.0f, -5.0f})));  // left
  EXPECT_FALSE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{6.0f, 0.0f, -5.0f})));   // right
  EXPECT_FALSE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{0.0f, 6.0f, -5.0f})));   // top
  EXPECT_FALSE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{0.0f, -6.0f, -5.0f})));  // bottom
  EXPECT_FALSE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{0.0f, 0.0f, -0.7f})));   // near
  EXPECT_FALSE(view_frustum_.Intersects(CreateBoundingBox(glm::vec3{0.0f, 0.0f, -11.0f})));  // far
}

TEST_F(ViewFrustumTest, IntersectsBoundingBoxInWorldSpace) {
  static constexpr glm::vec3 kPosition{10.0f, 20.0f, 30.0f};
  static constexpr glm::vec3 kForward{1.0f, 0.0f, 0.0f};
  static constexpr glm::vec3 kUp{0.0f, 1.0f, 0.0f};
  const auto view_transform = glm::lookAt(kPosition, kPosition + kForward, kUp);
  const vktf::ViewFrustum view_frustum{projection_transform_ * view_transform};
  EXPECT_TRUE(view_frustum.Intersects(CreateBoundingBox(kPosition + 5.0f * kForward)));
  EXPECT_FALSE(view_frustum.Intersects(CreateBoundingBox(kPosition - 5.0f * kForward)));
}

TEST(ViewFrustumDeathTest, AssertsWhenFarPlaneIsInfinite) {
  const auto projection_transform = glm::infinitePerspective(kFieldOfViewY, kAspectRatio, kZNear);
  EXPECT_DEBUG_DEATH((std::ignore = vktf::ViewFrustum{projection_transform}), "");
}

}  // namespace
