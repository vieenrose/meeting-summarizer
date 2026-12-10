cmake_minimum_required(VERSION 3.16)
project(mfa_host CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LITERT_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/third_party" CACHE PATH "Path to LiteRT headers")
set(LITERT_LIB "" CACHE FILEPATH "Path to libLiteRt shared/static library")
option(MFA_BUILD_TESTS "Build v8 C++ unit tests" ON)

find_package(OpenMP REQUIRED)
if(ANDROID OR CMAKE_CROSSCOMPILING)
  set(MFA_ARCH_FLAGS -O3 -march=armv8.2-a+dotprod+fp16)
else()
  set(MFA_ARCH_FLAGS -O3 -march=native)
endif()

add_library(mfa_guards STATIC mfa_guards.cc mfa_brief_v3.cc)
target_compile_options(mfa_guards PRIVATE ${MFA_ARCH_FLAGS} -fPIC -ffp-contract=off)

add_library(mfa SHARED mfa_engine.cc mfa_guards.cc mfa_brief_v3.cc i8_attn.cc split_attn.cc)
target_include_directories(mfa PRIVATE ${LITERT_INCLUDE})
target_compile_options(mfa PRIVATE ${MFA_ARCH_FLAGS} -ffp-contract=off)
target_link_libraries(mfa PRIVATE ${LITERT_LIB} OpenMP::OpenMP_CXX pthread)

if(LITERT_LIB)
  add_executable(mfa_host mfa_host.cc mfa_engine.cc mfa_guards.cc mfa_brief_v3.cc i8_attn.cc split_attn.cc)
  target_include_directories(mfa_host PRIVATE ${LITERT_INCLUDE})
  target_compile_options(mfa_host PRIVATE ${MFA_ARCH_FLAGS} -ffp-contract=off)
  target_link_libraries(mfa_host PRIVATE ${LITERT_LIB} OpenMP::OpenMP_CXX pthread)
endif()

if(MFA_BUILD_TESTS AND NOT ANDROID AND NOT CMAKE_CROSSCOMPILING)
  enable_testing()
  add_executable(test_v8_guards test_v8_guards.cc mfa_engine.cc mfa_guards.cc mfa_brief_v3.cc i8_attn.cc split_attn.cc)
  target_include_directories(test_v8_guards PRIVATE ${LITERT_INCLUDE})
  target_compile_options(test_v8_guards PRIVATE ${MFA_ARCH_FLAGS} -Wall -Wextra)
  target_link_libraries(test_v8_guards PRIVATE OpenMP::OpenMP_CXX pthread)
  add_test(NAME v8_guards COMMAND test_v8_guards)

  # Deterministic C++ side of the dry_mfa_v3.py parity harness (parity/guard_v3_parity.py).
  add_executable(guard_v3_cli parity/guard_v3_cli.cc mfa_guards.cc mfa_brief_v3.cc)
  target_compile_options(guard_v3_cli PRIVATE ${MFA_ARCH_FLAGS} -Wall -Wextra -ffp-contract=off)
endif()
