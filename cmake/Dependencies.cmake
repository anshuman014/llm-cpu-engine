include(FetchContent)
find_package(Git REQUIRED)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

# llama.cpp provides the GGUF reader and vocabulary. cpuinfer owns model execution.
function(cpuinfer_fetch_dependencies)
    set(BUILD_SHARED_LIBS OFF)
    set(GGML_METAL OFF)
    set(GGML_ACCELERATE OFF)
    set(GGML_BLAS OFF)
    set(GGML_NATIVE OFF)
    set(GGML_CPU OFF)
    set(GGML_OPENMP OFF)
    set(GGML_CCACHE OFF)
    set(LLAMA_BUILD_IS_DEV OFF)
    set(LLAMA_BUILD_COMMON OFF)
    set(LLAMA_BUILD_TESTS OFF)
    set(LLAMA_BUILD_TOOLS OFF)
    set(LLAMA_BUILD_EXAMPLES OFF)
    set(LLAMA_BUILD_SERVER OFF)
    set(LLAMA_BUILD_APP OFF)
    set(CLI11_BUILD_TESTS OFF)

    FetchContent_Declare(llama_cpp
        URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/44d50873b56b568c28ef2ad8d6445069feaa9fbd
        URL_HASH SHA256=c4ff42917031c3e4b8c7ca1ce3895283aaf24e18c6985d64d7006ef9a7f5cae4
        PATCH_COMMAND ${GIT_EXECUTABLE} apply ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/llama-startup.patch
    )
    FetchContent_Declare(cli11
        URL https://codeload.github.com/CLIUtils/CLI11/tar.gz/4160d259d961cd393fd8d67590a8c7d210207348
        URL_HASH SHA256=c91e8768600e61be11f7250e3cf3e71afd9d0f18f9c9e9e209a8e084ca08cd85
    )
    FetchContent_Declare(unordered_dense
        URL https://codeload.github.com/martinus/unordered_dense/tar.gz/3234af2c03549bc85656bfd3a86993bf1cd8aef1
        URL_HASH SHA256=aa68d77ef88475db710bf647017f5ccb13ceec6f55f3defa37e995b043eb990b
        SOURCE_SUBDIR include
    )
    FetchContent_MakeAvailable(llama_cpp cli11 unordered_dense)
    target_include_directories(llama SYSTEM PRIVATE ${unordered_dense_SOURCE_DIR}/include)
endfunction()

cpuinfer_fetch_dependencies()
