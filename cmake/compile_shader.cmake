find_package(glslang CONFIG REQUIRED)
get_target_property(GLSLANG_STANDALONE glslang::glslang-standalone LOCATION)

if(CMAKE_BUILD_TYPE STREQUAL Debug)
  set(GLSLANG_FLAGS -Od -gVS --enhanced-msgs --error-column)
else()
  set(GLSLANG_FLAGS -Os)
endif()

function(compile_shader GLSL_FILENAME GLSL_STAGE)
  set(GLSL_SOURCE_FILEPATH ${SHADERS_SOURCE_DIR}/${GLSL_FILENAME})
  set(GLSL_BINARY_FILEPATH ${SHADERS_BINARY_DIR}/${GLSL_FILENAME})
  set(SPIRV_BINARY_FILEPATH ${GLSL_BINARY_FILEPATH}.spv)

  add_custom_command(OUTPUT  ${SPIRV_BINARY_FILEPATH}
                     COMMAND ${GLSLANG_STANDALONE} -S ${GLSL_STAGE}
                                                   --target-env vulkan1.3
                                                   -o ${SPIRV_BINARY_FILEPATH}
                                                   ${GLSLANG_FLAGS}
                                                   ${GLSL_SOURCE_FILEPATH}
                     DEPENDS ${GLSL_SOURCE_FILEPATH} ${GLSLANG_STANDALONE}
                     COMMENT "Compiling ${GLSL_SOURCE_FILEPATH}")

  list(APPEND SPIRV_BINARY_FILEPATHS ${SPIRV_BINARY_FILEPATH})
  return(PROPAGATE SPIRV_BINARY_FILEPATHS)
endfunction()
