module;

#include <algorithm>
#include <array>
#include <cassert>

#include <glm/glm.hpp>

export module view_frustum;

import bounding_box;

namespace vktf {

/**
 * @brief A view frustum for use in culling.
 * @details This class enables view frustum culling, a performance optimization that prevents rendering a mesh when not
 *          visible in the camera's view.
 */
export class [[nodiscard]] ViewFrustum {
public:
  /**
   * @brief Creates a @ref ViewFrustum.
   * @param view_projection_transform The view-projection matrix used to derive the view frustum planes in world-space.
   * @warning @p view_projection_transform must have a finite far plane and a depth range from 0 to 1.
   */
  explicit ViewFrustum(const glm::mat4& view_projection_transform);

  /**
   * @brief Tests if a bounding box intersects with the view frustum.
   * @param world_bounding_box The world-space bounding box to test for intersection with the view frustum.
   * @return @c true if the bounding box intersects with the view frustum, otherwise @c false.
   * @note This test is approximate and may return @c true if a bounding box is just outside the view frustum.
   */
  [[nodiscard]] bool Intersects(const BoundingBox& world_bounding_box) const;

private:
  std::array<glm::vec4, 6> planes_;
};

}  // namespace vktf

module :private;

namespace vktf {

namespace {

glm::vec4 Normalize(const glm::vec4 plane) {
  const glm::vec3 normal{plane.x, plane.y, plane.z};
  const auto length = glm::length(normal);
  assert(length > 0);
  return plane / length;
}

std::array<glm::vec4, 6> GetPlanes(const glm::mat4& view_projection_transform) {
  return std::array{Normalize(view_projection_transform[3] + view_projection_transform[0]),   // left plane
                    Normalize(view_projection_transform[3] - view_projection_transform[0]),   // right plane
                    Normalize(view_projection_transform[3] + view_projection_transform[1]),   // top plane
                    Normalize(view_projection_transform[3] - view_projection_transform[1]),   // bottom plane
                    Normalize(view_projection_transform[2]),                                  // near plane
                    Normalize(view_projection_transform[3] - view_projection_transform[2])};  // far plane
}

}  // namespace

ViewFrustum::ViewFrustum(const glm::mat4& view_projection_transform)
    : planes_{GetPlanes(glm::transpose(view_projection_transform))}  // plane equations operate on matrix rows
{}

bool ViewFrustum::Intersects(const BoundingBox& world_bounding_box) const {
  const auto min = world_bounding_box.min();
  const auto max = world_bounding_box.max();

  return std::ranges::all_of(planes_, [min, max](const auto plane) {
    const glm::vec3 normal{plane.x, plane.y, plane.z};
    const glm::vec4 positive_vertex{normal.x >= 0.0f ? max.x : min.x,
                                    normal.y >= 0.0f ? max.y : min.y,
                                    normal.z >= 0.0f ? max.z : min.z,
                                    1.0f};
    return glm::dot(plane, positive_vertex) >= 0.0f;
  });
}

}  // namespace vktf
