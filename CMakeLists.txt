#
# === CMake lists for the mlpack_sandbox ===
#
# Normally configured through superbuild/CMakeLists.txt, which downloads the
# dependencies and passes their locations in. It can also be configured
# directly if the dependencies are already available:
#
#   MLPACK_INCLUDE_DIR      directory containing mlpack.hpp (mlpack 4.x)
#   ARMADILLO_INCLUDE_DIR   directory containing the `armadillo` header
#   ENSMALLEN_INCLUDE_DIR   directory containing ensmallen.hpp
#   CEREAL_INCLUDE_DIR      directory containing cereal/cereal.hpp
#   OPENBLAS_DIR            (Windows) directory with libopenblas.lib/.dll
#   IMGUI_PATH, IMPLOT_PATH Dear ImGui / ImPlot source directories
#   CMAKE_PREFIX_PATH       must allow find_package(glfw3)
#

cmake_minimum_required(VERSION 3.20 FATAL_ERROR)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(cmake/GetGitRevisionDescription.cmake)

#
# === Project description and (meta) information ===
#

get_git_head_revision(GIT_REFSPEC GIT_SHA1)
string(SUBSTRING "${GIT_SHA1}" 0 12 GIT_REV)
if(NOT GIT_SHA1)
    set(GIT_REV "0")
endif()

set(META_PROJECT_NAME        "mlpack_sandbox")
set(META_PROJECT_DESCRIPTION "mlpack_sandbox project embryo")
set(META_AUTHOR_ORGANIZATION "My Company")
set(META_AUTHOR_DOMAIN       "https://github.com/Rusnac-Ivan/mlpack_sandbox.git")
set(META_AUTHOR_MAINTAINER   "rusnacivan62@gmail.com")
set(META_VERSION_MAJOR       "1")
set(META_VERSION_MINOR       "1")
set(META_VERSION_PATCH       "0")
set(META_VERSION_REVISION    "${GIT_REV}")
set(META_VERSION             "${META_VERSION_MAJOR}.${META_VERSION_MINOR}.${META_VERSION_PATCH}")
set(META_NAME_VERSION        "${META_PROJECT_NAME} v${META_VERSION} (${META_VERSION_REVISION})")

set(META_MNIST_DATA_PATH  "${CMAKE_CURRENT_SOURCE_DIR}/MNIST_DATABASE")

string(MAKE_C_IDENTIFIER ${META_PROJECT_NAME} META_PROJECT_ID)
string(TOUPPER ${META_PROJECT_ID} META_PROJECT_ID)

#
# === Declare project ===
#

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

project(${META_PROJECT_NAME} LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

file(WRITE "${PROJECT_BINARY_DIR}/VERSION" "${META_NAME_VERSION}")

set(SRC_ROOT_PATH     "${CMAKE_CURRENT_SOURCE_DIR}/source")
set(INCLUDE_ROOT_PATH "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(GENERATED_PATH    "${PROJECT_BINARY_DIR}/generated")

# The version header is generated into the build tree, not the source tree.
configure_file(${INCLUDE_ROOT_PATH}/version.h.in ${GENERATED_PATH}/${META_PROJECT_NAME}-version.h @ONLY)

file(GLOB_RECURSE INCLUDE_LIST CONFIGURE_DEPENDS LIST_DIRECTORIES false
    "${INCLUDE_ROOT_PATH}/*.hpp"
    "${INCLUDE_ROOT_PATH}/*.h"
)
file(GLOB_RECURSE SOURCE_LIST CONFIGURE_DEPENDS LIST_DIRECTORIES false
    "${SRC_ROOT_PATH}/*.c"
    "${SRC_ROOT_PATH}/*.cpp"
    "${SRC_ROOT_PATH}/*.h"
    "${SRC_ROOT_PATH}/*.hpp"
)
source_group(TREE "${INCLUDE_ROOT_PATH}" PREFIX "include" FILES ${INCLUDE_LIST})
source_group(TREE "${SRC_ROOT_PATH}"     PREFIX "source"  FILES ${SOURCE_LIST})

#
# === Dear ImGui + ImPlot (compiled from source) ===
#

find_package(glfw3 3.4 CONFIG REQUIRED)

if(NOT IMGUI_PATH OR NOT EXISTS "${IMGUI_PATH}/imgui.h")
    message(FATAL_ERROR "IMGUI_PATH is not set or does not contain imgui.h")
endif()
if(NOT IMPLOT_PATH OR NOT EXISTS "${IMPLOT_PATH}/implot.h")
    message(FATAL_ERROR "IMPLOT_PATH is not set or does not contain implot.h")
endif()

add_library(imgui STATIC
    ${IMGUI_PATH}/imgui.cpp
    ${IMGUI_PATH}/imgui_demo.cpp
    ${IMGUI_PATH}/imgui_draw.cpp
    ${IMGUI_PATH}/imgui_tables.cpp
    ${IMGUI_PATH}/imgui_widgets.cpp
    ${IMGUI_PATH}/backends/imgui_impl_opengl3.cpp
    ${IMGUI_PATH}/backends/imgui_impl_glfw.cpp
    ${IMPLOT_PATH}/implot.cpp
    ${IMPLOT_PATH}/implot_items.cpp
    ${IMPLOT_PATH}/implot_demo.cpp
)
target_include_directories(imgui PUBLIC ${IMGUI_PATH} ${IMPLOT_PATH})
target_link_libraries(imgui PUBLIC glfw)
set_target_properties(imgui PROPERTIES FOLDER "dependencies")

#
# === Application ===
#

add_executable(${PROJECT_NAME} ${INCLUDE_LIST} ${SOURCE_LIST})
target_include_directories(${PROJECT_NAME} PRIVATE ${INCLUDE_ROOT_PATH} ${SRC_ROOT_PATH} ${GENERATED_PATH})
target_compile_definitions(${PROJECT_NAME} PRIVATE GLFW_INCLUDE_NONE)
target_link_libraries(${PROJECT_NAME} PRIVATE imgui)
set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT ${PROJECT_NAME})

if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE /bigobj /permissive- /Zc:__cplusplus /utf-8)
    target_compile_definitions(${PROJECT_NAME} PRIVATE NOMINMAX _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS)
    # mlpack refuses MSVC's OpenMP 2.0 (/openmp), so OpenMP stays disabled.
endif()

# Armadillo's run-time bounds checks make training extremely slow; keep them
# only in Debug builds.
target_compile_definitions(${PROJECT_NAME} PRIVATE $<$<NOT:$<CONFIG:Debug>>:ARMA_NO_DEBUG>)

#
# === mlpack 4 and its header-only dependencies ===
#

find_path(MLPACK_INCLUDE_DIR    NAMES mlpack.hpp        REQUIRED)
find_path(ARMADILLO_INCLUDE_DIR NAMES armadillo         REQUIRED)
find_path(ENSMALLEN_INCLUDE_DIR NAMES ensmallen.hpp     REQUIRED)
find_path(CEREAL_INCLUDE_DIR    NAMES cereal/cereal.hpp REQUIRED)

target_include_directories(${PROJECT_NAME} SYSTEM PRIVATE
    ${MLPACK_INCLUDE_DIR}
    ${ARMADILLO_INCLUDE_DIR}
    ${ENSMALLEN_INCLUDE_DIR}
    ${CEREAL_INCLUDE_DIR}
)

# Armadillo is used header-only and linked directly against BLAS/LAPACK.
target_compile_definitions(${PROJECT_NAME} PRIVATE ARMA_DONT_USE_WRAPPER)

if(WIN32)
    # Armadillo ships a pre-built OpenBLAS (BLAS + LAPACK) for 64-bit MSVC.
    find_library(OPENBLAS_LIBRARY NAMES libopenblas openblas HINTS ${OPENBLAS_DIR} REQUIRED)
    find_file(OPENBLAS_DLL NAMES libopenblas.dll HINTS ${OPENBLAS_DIR} REQUIRED)
    target_link_libraries(${PROJECT_NAME} PRIVATE ${OPENBLAS_LIBRARY})
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${OPENBLAS_DLL} $<TARGET_FILE_DIR:${PROJECT_NAME}>
        COMMENT "Copying libopenblas.dll next to the executable"
    )
else()
    find_package(BLAS REQUIRED)
    find_package(LAPACK REQUIRED)
    find_package(Threads REQUIRED)
    target_link_libraries(${PROJECT_NAME} PRIVATE ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES} Threads::Threads)
endif()
