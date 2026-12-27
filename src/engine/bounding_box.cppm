module;

#include <algorithm>
#include <cassert>

#include <glm/ext/matrix_common.hpp>
#include <glm/glm.hpp>

export module bounding_box;

namespace vktf {

/**
 * @brief An axis-aligned bounding box.
 * @details This class represents a box aligned with the coordinate axes that encloses a mesh. It enables efficient
 *          intersection tests, such as view frustum culling, by approximating complex geometry with a simple shape.
 */
export class [[nodiscard]] BoundingBox {
public:
  /**
   * @brief Creates a @ref BoundingBox.
   * @param min The minimum corner of the bounding box.
   * @param max The maximum corner of the bounding box.
   * @warning The components of @p min must be less than or equal to @p max.
   */
  constexpr BoundingBox(const glm::vec3 min, const glm::vec3 max) noexcept : min_{min}, max_{max} {
    assert(glm::all(glm::lessThanEqual(min, max)));
  }

  /** @brief Gets the minimum corner of the bounding box. */
  [[nodiscard]] constexpr glm::vec3 min() const noexcept { return min_; }

  /** @brief Gets the maximum corner of the bounding box. */
  [[nodiscard]] constexpr glm::vec3 max() const noexcept { return max_; }

  /** @brief Gets the center point of the bounding box. */
  [[nodiscard]] constexpr glm::vec3 center() const noexcept { return (max_ + min_) / 2.0f; }

  /** @brief Gets the vector from the center to the maximum corner of the bounding box. */
  [[nodiscard]] constexpr glm::vec3 extent() const noexcept { return size() / 2.0f; }

  /** @brief Gets the vector from the minimum corner to the maximum corner of the bounding box. */
  [[nodiscard]] constexpr glm::vec3 size() const noexcept { return max_ - min_; }

private:
  glm::vec3 min_;
  glm::vec3 max_;
};

/**
 * @brief Transforms an axis-aligned bounding box to a new coordinate space.
 * @param bounding_box The bounding box to transform.
 * @param transform The affine transform matrix defining the basis vectors for the new coordinate space.
 * @return A new axis-aligned bounding box enclosing @p bounding_box transformed by the matrix @p transform.
 * @note Each transform may enlarge the bounding box. Prefer combining matrices to transforming the result repeatedly.
 */
export [[nodiscard]] constexpr BoundingBox Transform(const BoundingBox& bounding_box, const glm::mat4& transform) {
  const auto center = bounding_box.center();
  const auto extent = bounding_box.extent();
  const glm::vec3 new_center = transform * glm::vec4{center, 1.0f};
  const auto new_extent = glm::abs(glm::mat3{transform}) * extent;
  return BoundingBox{new_center - new_extent, new_center + new_extent};
}

/**
 * @brief Computes the union of two axis-aligned bounding boxes.
 * @param lhs The first bounding box.
 * @param rhs The second bounding box.
 * @return The smallest axis-aligned bounding box enclosing both @p lhs and @p rhs.
 */
export [[nodiscard]] constexpr BoundingBox Union(const BoundingBox& lhs, const BoundingBox& rhs) {
  const auto lhs_min = lhs.min();
  const auto lhs_max = lhs.max();
  const auto rhs_min = rhs.min();
  const auto rhs_max = rhs.max();
  const glm::vec3 min{std::min(lhs_min.x, rhs_min.x), std::min(lhs_min.y, rhs_min.y), std::min(lhs_min.z, rhs_min.z)};
  const glm::vec3 max{std::max(lhs_max.x, rhs_max.x), std::max(lhs_max.y, rhs_max.y), std::max(lhs_max.z, rhs_max.z)};
  return BoundingBox{min, max};
}

}  // namespace vktf
