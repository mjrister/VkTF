#include <tuple>

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>
#include <gtest/gtest.h>

import camera;

namespace {

constexpr auto kHalfPi = glm::half_pi<float>();
constexpr auto kQuarterPi = glm::quarter_pi<float>();
constexpr auto kEpsilon = 1.0e-6f;

constexpr glm::vec3 kZeroVector{0.0f};
constexpr glm::vec3 kRight{1.0f, 0.0f, 0.0f};
constexpr glm::vec3 kUp{0.0f, 1.0f, 0.0f};
constexpr glm::vec3 kBackward{0.0f, 0.0f, 1.0f};
constexpr auto kForward = -kBackward;

constexpr glm::vec3 kPosition{0.0f, 1.0f, 2.0f};
constexpr glm::vec3 kDirection{1.0f, 0.0f, 0.0f};
constexpr vktf::Camera::Perspective kPerspective{.field_of_view_y = kHalfPi,
                                                 .aspect_ratio = 16.0f / 9.0f,
                                                 .z_near = 0.1f,
                                                 .z_far = 100.0f};

class CameraTest : public testing::Test {
protected:
  vktf::Camera camera_{kPosition, kDirection, kPerspective};
};

void ExpectNearEqual(const glm::vec3 lhs, const glm::vec3 rhs) {
  for (auto i = 0; i < glm::vec3::length(); ++i) {
    EXPECT_NEAR(lhs[i], rhs[i], kEpsilon);
  }
}

void ExpectNearEqual(const glm::quat lhs, const glm::quat rhs) {
  for (auto i = 0; i < glm::quat::length(); ++i) {
    EXPECT_NEAR(lhs[i], rhs[i], kEpsilon);
  }
}

template <glm::length_t N, glm::length_t M>
void ExpectNearEqual(const glm::mat<N, M, float>& lhs, const glm::mat<N, M, float>& rhs) {
  for (auto i = 0; i < N; ++i) {
    for (auto j = 0; j < M; ++j) {
      EXPECT_NEAR(lhs[i][j], rhs[i][j], kEpsilon);
    }
  }
}

TEST_F(CameraTest, IsCreatedWithGivenPositionAndDirection) {
  ExpectNearEqual(camera_.position(), kPosition);
  ExpectNearEqual(camera_.orientation(), glm::quatLookAt(kDirection, kUp));
}

TEST_F(CameraTest, GetsViewTransformFromPositionAndOrientation) {
  const auto view_transform = glm::lookAt(kPosition, kPosition + kDirection, kUp);
  ExpectNearEqual(camera_.GetViewTransform(), view_transform);
}

TEST_F(CameraTest, GetsProjectionTransformFromPerspective) {
  const auto projection_transform = camera_.GetProjectionTransform();
  const auto [_, aspect_ratio, z_near, z_far] = kPerspective;

  const auto near_top_right = projection_transform * glm::vec4{aspect_ratio * z_near, z_near, -z_near, 1.0f};
  ExpectNearEqual(glm::vec3{near_top_right} / near_top_right.w, glm::vec3{1.0f, -1.0f, 0.0f});

  const auto far_bottom_left = projection_transform * glm::vec4{-aspect_ratio * z_far, -z_far, -z_far, 1.0f};
  ExpectNearEqual(glm::vec3{far_bottom_left} / far_bottom_left.w, glm::vec3{-1.0f, 1.0f, 1.0f});
}

TEST_F(CameraTest, TranslatesAlongLocalAxes) {
  camera_.Translate(kForward);
  ExpectNearEqual(camera_.position(), kPosition + kDirection);
}

TEST_F(CameraTest, RotatesPitchAroundLocalRightAxis) {
  camera_.Rotate(kQuarterPi, 0.0f);
  ExpectNearEqual(camera_.orientation() * kForward, glm::normalize(kRight + kUp));
}

TEST_F(CameraTest, RotatesYawAroundWorldUpAxis) {
  vktf::Camera camera{kPosition, kRight + kUp, kPerspective};
  camera.Rotate(0.0f, kHalfPi);
  ExpectNearEqual(camera.orientation() * kForward, glm::normalize(kForward + kUp));
}

TEST(CameraDeathTest, AssertsWhenDirectionIsZeroVector) {
  EXPECT_DEBUG_DEATH((std::ignore = vktf::Camera{kPosition, kZeroVector, kPerspective}), "");
}

TEST(CameraDeathTest, AssertsWhenPerspectiveIsInvalid) {
  auto invalid_field_of_view = kPerspective;
  invalid_field_of_view.field_of_view_y = 0.0f;
  EXPECT_DEBUG_DEATH((std::ignore = vktf::Camera{kPosition, kDirection, invalid_field_of_view}), "");

  invalid_field_of_view.field_of_view_y = glm::pi<float>();
  EXPECT_DEBUG_DEATH((std::ignore = vktf::Camera{kPosition, kDirection, invalid_field_of_view}), "");

  auto invalid_aspect_ratio = kPerspective;
  invalid_aspect_ratio.aspect_ratio = 0.0f;
  EXPECT_DEBUG_DEATH((std::ignore = vktf::Camera{kPosition, kDirection, invalid_aspect_ratio}), "");

  auto invalid_z_near = kPerspective;
  invalid_z_near.z_near = 0.0f;
  EXPECT_DEBUG_DEATH((std::ignore = vktf::Camera{kPosition, kDirection, invalid_z_near}), "");

  auto invalid_z_far = kPerspective;
  invalid_z_far.z_far = invalid_z_far.z_near;
  EXPECT_DEBUG_DEATH((std::ignore = vktf::Camera{kPosition, kDirection, invalid_z_far}), "");
}

}  // namespace
