cmake_minimum_required(VERSION 3.24)
project(gigachat_decision LANGUAGES C CXX)

add_executable(score score.cpp)
target_compile_features(score PRIVATE cxx_std_20)

if(LLAMA_LIB_DIR)
    # Reuse an existing shared build of the same revision without rebuilding CUDA.
    if(NOT EXISTS "${LLAMA_SRC}/common/fit.h")
        message(FATAL_ERROR "Set LLAMA_SRC to the corresponding llama.cpp checkout")
    endif()
    target_include_directories(score PRIVATE "${LLAMA_SRC}/common" "${LLAMA_SRC}/include"
        "${LLAMA_SRC}/ggml/include" "${LLAMA_SRC}/vendor")
    target_link_directories(score PRIVATE "${LLAMA_LIB_DIR}")
    target_link_libraries(score PRIVATE llama-common llama ggml ggml-base)
else()
    include(FetchContent)
    option(GGML_CUDA "Build the NVIDIA backend" ON)
    set(LLAMA_BUILD_COMMON ON CACHE BOOL "Build llama.cpp common helpers")
    set(LLAMA_OPENSSL OFF CACHE BOOL "No network access from the native worker")
    FetchContent_Declare(llama_cpp
        URL https://codeload.github.com/ajpqs/test_llama.cpp/tar.gz/0541e50e2fd463b376a3332fd891243aa5ce9c6a
        URL_HASH SHA256=76314f12cdb56558fb1758059fd317bdd85604b8f778aa5546559656c8ff9346)
    FetchContent_MakeAvailable(llama_cpp)
    target_link_libraries(score PRIVATE llama-common llama)
endif()
