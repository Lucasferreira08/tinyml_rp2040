# == DO NOT EDIT THE FOLLOWING LINES for the Raspberry Pi Pico VS Code Extension to work ==
if(WIN32)
    set(USERHOME $ENV{USERPROFILE})
else()
    set(USERHOME $ENV{HOME})
endif()
set(sdkVersion 2.2.0)
set(toolchainVersion 14_2_Rel1)
set(picotoolVersion 2.2.0-a4)
set(picoVscode ${USERHOME}/.pico-sdk/cmake/pico-vscode.cmake)
if (EXISTS ${picoVscode})
    include(${picoVscode})
endif()
# ====================================================================================
set(PICO_BOARD pico CACHE STRING "Board type")

cmake_minimum_required(VERSION 3.13)

# Initialize Pico SDK
include(pico_sdk_import.cmake)

project(tinyml_rp2040 C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 11)

pico_sdk_init()

add_executable(tinyml_rp2040
    src/main.cpp
)

pico_enable_stdio_uart(tinyml_rp2040 1)
pico_enable_stdio_usb(tinyml_rp2040 1)

# Fetch TFLM for Pico
include(FetchContent)
FetchContent_Declare(
    pico_tflmicro
    GIT_REPOSITORY https://github.com/raspberrypi/pico-tflmicro.git
    GIT_TAG        main
)
FetchContent_GetProperties(pico_tflmicro)
if(NOT pico_tflmicro_POPULATED)
    FetchContent_Populate(pico_tflmicro)
    
    # Patch pico-tflmicro CMakeLists.txt to disable tests and examples
    file(READ "${pico_tflmicro_SOURCE_DIR}/CMakeLists.txt" TFLM_CMAKE_CONTENT)
    
    # Remove add_subdirectory("examples/...") and add_subdirectory("tests/...")
    string(REGEX REPLACE "add_subdirectory\\(\"examples/[^\"]*\"\\)" "" TFLM_CMAKE_CONTENT "${TFLM_CMAKE_CONTENT}")
    string(REGEX REPLACE "add_subdirectory\\(\"tests/[^\"]*\"\\)" "" TFLM_CMAKE_CONTENT "${TFLM_CMAKE_CONTENT}")
    
    file(WRITE "${pico_tflmicro_SOURCE_DIR}/CMakeLists.txt" "${TFLM_CMAKE_CONTENT}")
    
    add_subdirectory(${pico_tflmicro_SOURCE_DIR} ${pico_tflmicro_BINARY_DIR})
endif()

# Include directories
target_include_directories(tinyml_rp2040 PRIVATE
    src
    ${pico_tflmicro_SOURCE_DIR}/src
    ${pico_tflmicro_SOURCE_DIR}/src/tensorflow/lite/micro/tools/make/downloads/flatbuffers/include
    ${pico_tflmicro_SOURCE_DIR}/src/tensorflow/lite/micro/tools/make/downloads/gemmlowp
)

# Link Libraries
target_link_libraries(tinyml_rp2040
    pico_stdlib
    pico-tflmicro
)

pico_add_extra_outputs(tinyml_rp2040)
