#include <sstream>
#include <stdexcept>
#include <tuple>

#include <glslang/Include/glslang_c_interface.h>
#include <gtest/gtest.h>

import glslang_compiler;
import log;

namespace {

constexpr auto kShaderStage = GLSLANG_STAGE_VERTEX;
constexpr vktf::SpirvWord kSpirvMagicNumber = 0x07230203;

constexpr auto* kValidShader = R"(
  #version 460
  void main() { gl_Position = vec4(0.0); }
)";

constexpr auto* kShaderWithSyntaxError = R"(
  #version 460
  void main() { gl_Position = }
)";

constexpr auto* kShaderWithoutEntryPoint = R"(
  #version 460
  vec4 GetPosition() { return vec4(0.0); }
)";

class GlslangCompilerTest : public testing::Test {
protected:
  std::ostringstream info_ostream_;
  std::ostringstream warning_ostream_;
  std::ostringstream error_ostream_;
  vktf::Log log_{info_ostream_, warning_ostream_, error_ostream_};
};

TEST_F(GlslangCompilerTest, CompilesValidShaderToSpirv) {
  static const auto spirv_binary = vktf::glslang::Compile(kValidShader, kShaderStage, log_);
  ASSERT_FALSE(spirv_binary.empty());
  EXPECT_EQ(spirv_binary.front(), kSpirvMagicNumber);
}

TEST_F(GlslangCompilerTest, ThrowsWhenShaderHasSyntaxError) {
  EXPECT_THROW((std::ignore = vktf::glslang::Compile(kShaderWithSyntaxError, kShaderStage, log_)), std::runtime_error);
}

TEST_F(GlslangCompilerTest, ThrowsWhenShaderIsMissingEntryPoint) {
  EXPECT_THROW((std::ignore = vktf::glslang::Compile(kShaderWithoutEntryPoint, kShaderStage, log_)),
               std::runtime_error);
}

TEST_F(GlslangCompilerTest, LogsMessagesToTheInfoStreamWhenCompilationFails) {
  EXPECT_THROW((std::ignore = vktf::glslang::Compile(kShaderWithSyntaxError, kShaderStage, log_)), std::runtime_error);
  EXPECT_NE(info_ostream_.tellp(), 0);  // avoid checking message contents because they may vary by glslang version
  EXPECT_EQ(warning_ostream_.tellp(), 0);
  EXPECT_EQ(error_ostream_.tellp(), 0);
}

}  // namespace
