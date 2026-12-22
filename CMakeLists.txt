cmake_minimum_required(VERSION 4.5)
project(VkTF VERSION 0.2.0 LANGUAGES CXX)

add_subdirectory(src)

enable_testing()
add_subdirectory(tests)
