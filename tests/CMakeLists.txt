add_executable(tests engine/bounding_box_test.cpp
                     engine/camera_test.cpp
                     engine/data_view_test.cpp
                     engine/delta_time_test.cpp
                     engine/glslang_compiler_test.cpp
                     engine/gltf_asset_test.cpp
                     engine/ktx_texture_test.cpp
                     engine/log_test.cpp
                     engine/view_frustum_test.cpp)

find_package(GTest CONFIG REQUIRED)

target_link_libraries(tests PRIVATE GTest::gtest_main engine)

include(GoogleTest)
gtest_discover_tests(tests)
