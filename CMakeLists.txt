cmake_minimum_required(VERSION 3.20)
project(llm_cpu_engine LANGUAGES CXX)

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

add_executable(llm-cpu-engine src/main.cpp)
target_link_libraries(llm-cpu-engine PRIVATE cpuinfer_core CLI11::CLI11 llama)

foreach(target cpuinfer_core llm-cpu-engine)
    target_compile_options(${target} PRIVATE -O3 -Wall -Wextra -Wpedantic)
endforeach()

add_executable(llm-cpu-engine-check tests/check_kv_cache.cpp)
target_link_libraries(llm-cpu-engine-check PRIVATE cpuinfer_core CLI11::CLI11 llama)
target_compile_options(llm-cpu-engine-check PRIVATE -O3 -Wall -Wextra -Wpedantic)
