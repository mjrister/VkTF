# VkTF

A physically based Vulkan glTF renderer in C++23.

## Features

* Modern, cross-platform foundation built with C++23, Vulkan, CMake, and vcpkg
* Physically based rendering (PBR) with a metallic-roughness workflow
* Data-oriented glTF 2.0 asset loading pipeline
* Basis Universal and KTX 2.0 texture compression
* GPU memory management with Vulkan Memory Allocator (VMA)
* Runtime GLSL compilation and precompiled SPIR-V shader loading
* View frustum culling
* Normal mapping
* Multisample anti-aliasing (MSAA)

## Quickstart

This example uses the high-level API to load and render a scene composed of multiple glTF assets.

```C++
const vktf::Window window{"VkTF"};
vktf::Engine engine{window};

if (auto scene = engine.Load({"path/to/asset0.gltf", "path/to/asset1.gltf"})) {
  engine.Run(window, [&](const auto delta_time) {
    // Process input events, run physics simulations, etc.
    engine.Render(*scene);
  });
}
```

## Requirements

* [CMake](https://cmake.org/download/) 4.5 or newer, [Ninja](https://ninja-build.org/), and a C++23 compiler
* A graphics driver that supports Vulkan 1.3
* The [Vulkan SDK](https://www.lunarg.com/vulkan-sdk/) to enable [validation layers](https://vulkan.lunarg.com/doc/view/latest/windows/validation_layers.html) in debug builds
* [Address Sanitizer](https://clang.llvm.org/docs/AddressSanitizer.html) for debug builds
* [Git LFS](https://git-lfs.com) for the sample assets

After cloning, run:

    git submodule update --init
    git lfs pull

CMake then uses [vcpkg](https://vcpkg.io) to install the dependencies listed in [vcpkg.json](vcpkg.json).

### Vulkan

This project requires a graphics driver that supports Vulkan 1.3. It uses [Vulkan-Hpp](https://github.com/KhronosGroup/Vulkan-Hpp) to load Vulkan dynamically instead of linking against `vulkan-1.lib`. As a result, the [Vulkan SDK](https://www.lunarg.com/vulkan-sdk/) is only required for debug builds, which enable [validation layers](https://vulkan.lunarg.com/doc/view/latest/windows/validation_layers.html) by default.

### Package Management

This project uses [`vcpkg`](https://vcpkg.io) to manage external dependencies. To get started, run `git submodule update --init` to clone `vcpkg` as a git submodule. CMake then uses it to download, compile, and link the libraries listed in the [vcpkg.json](vcpkg.json) manifest.

### Git LFS

Sample assets are stored with [Git LFS](https://git-lfs.com). Install it and run `git lfs install` before cloning, or `git lfs pull` afterwards.

### Address Sanitizer

This project enables [Address Sanitizer](https://clang.llvm.org/docs/AddressSanitizer.html) (ASan) for debug builds. On Linux, ASan should already be available with any version of GCC or Clang that supports C++23. On Windows, it must be installed separately by following [Microsoft's instructions](https://learn.microsoft.com/en-us/cpp/sanitizers/asan?view=msvc-170#install-addresssanitizer).

## Build

The simplest way to build the project is with an IDE that supports CMake. You can also build from the command line using CMake presets. For example, to use the `windows-release` preset, run:

```bash
cmake --preset windows-release
cmake --build --preset windows-release
```

To list the available configure and build presets, run `cmake --list-presets` and `cmake --build --list-presets`, respectively. Only x64 builds are currently supported. On Windows, `cl` and `ninja` must be on your path. Both are available by default in the Developer Command Prompt for Visual Studio.

## Test

This project uses [Google Test](https://github.com/google/googletest) for unit testing. After building the project, run the tests with [CTest](https://cmake.org/cmake/help/book/mastering-cmake/chapter/Testing%20With%20CMake%20and%20CTest.html). For example, to use the `windows-release` preset, run:

```bash
ctest --preset windows-release
```

To list the available test presets, run `ctest --list-presets`. You can also run the test executable directly from `out/build/<cmake-preset>/tests`.

## Run

After building the project, you can find the sample glTF viewer in `out/build/<cmake-preset>/src/game`. Use the `WASD` keys to move the camera, and hold the left mouse button and drag to rotate it. Press `ESC` to close the application.
