cmake_minimum_required(VERSION 3.20)
project(cpuinfer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(cmake/Dependencies.cmake)

add_library(cpuinfer_core STATIC
    src/gguf.cpp
    src/tokenizer.cpp
    src/model.cpp
    src/backend_scalar.cpp
    src/backend_neon.cpp
    src/thread_pool.cpp
    src/engine.cpp
)
target_include_directories(cpuinfer_core PUBLIC include)
target_link_libraries(cpuinfer_core PRIVATE ggml-base llama)

add_executable(cpuinfer src/main.cpp)
target_link_libraries(cpuinfer PRIVATE cpuinfer_core CLI11::CLI11 llama)

foreach(target cpuinfer_core cpuinfer)
    target_compile_options(${target} PRIVATE -O3 -Wall -Wextra -Wpedantic)
endforeach()

add_executable(cpuinfer_check tests/check_kv_cache.cpp)
target_link_libraries(cpuinfer_check PRIVATE cpuinfer_core CLI11::CLI11 llama)
target_compile_options(cpuinfer_check PRIVATE -O3 -Wall -Wextra -Wpedantic)
