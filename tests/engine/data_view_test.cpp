#include <array>
#include <numbers>
#include <tuple>
#include <type_traits>

#include <gtest/gtest.h>

import data_view;

namespace {

using DataType = float;

TEST(DataViewTest, IsEmptyByDefault) {
  static constexpr vktf::DataView<int> kDataView;

  static_assert(kDataView.data() == nullptr);
  static_assert(kDataView.size() == 0);
  static_assert(kDataView.size_bytes() == 0);
}

TEST(DataViewTest, IsCreatedFromSingleValue) {
  static constexpr auto kData = std::numbers::pi_v<DataType>;
  static constexpr vktf::DataView kDataView{kData};

  static_assert(kDataView.data() == &kData);
  static_assert(kDataView.size() == 1);
  static_assert(kDataView.size_bytes() == sizeof(DataType));
}

TEST(DataViewTest, IsCreatedFromPointerAndSize) {
  static constexpr std::array kData{0.0f, 1.0f, 2.0f};
  static constexpr auto kOffset = 1;
  static constexpr auto* kDataViewPtr = &kData[kOffset];
  static constexpr auto kDataViewSize = kData.size() - kOffset;
  static constexpr vktf::DataView kDataView{kDataViewPtr, kDataViewSize};

  static_assert(kDataView.data() == kDataViewPtr);
  static_assert(kDataView.size() == kDataViewSize);
  static_assert(kDataView.size_bytes() == sizeof(DataType) * kDataViewSize);
}

TEST(DataViewTest, IsCreatedFromCArray) {
  static constexpr DataType kData[] = {1.0f, 2.0f, 3.0f};  // NOLINT(*-c-arrays)
  static constexpr auto kDataViewSize = std::size(kData);
  static constexpr vktf::DataView kDataView{kData};

  static_assert(kDataView.data() == kData);
  static_assert(kDataView.size() == kDataViewSize);
  static_assert(kDataView.size_bytes() == sizeof(DataType) * kDataViewSize);
}

TEST(DataViewTest, IsCreatedFromDataRange) {
  static constexpr std::array kData{0.0f, 1.0f, 2.0f};
  static constexpr vktf::DataView kDataView{kData};

  static_assert(kDataView.data() == kData.data());
  static_assert(kDataView.size() == kData.size());
  static_assert(kDataView.size_bytes() == sizeof(DataType) * kData.size());
}

TEST(DataViewTest, SupportsImplicitConversion) {
  using DataView = vktf::DataView<DataType>;

  static_assert(std::is_convertible_v<const DataType&, DataView>);
  static_assert(std::is_convertible_v<const DataType(&)[3], DataView>);  // NOLINT(*-c-arrays)
  static_assert(std::is_convertible_v<const std::array<DataType, 3>&, DataView>);
}

TEST(DataViewDeathTest, AssertsWhenPointerIsNullAndSizeIsNonZero) {
  EXPECT_DEBUG_DEATH((std::ignore = vktf::DataView<int>{nullptr, 1}), "");
}

}  // namespace
