#
# === Superbuild for mlpack_sandbox ===
#
# Downloads / builds every dependency and then builds the application itself.
#
#   cmake -S superbuild -B build
#   cmake --build build --config Release
#
# mlpack 4, Armadillo, ensmallen and cereal are header-only, so they are only
# downloaded. GLFW is the only dependency that is compiled. Dear ImGui and
# ImPlot sources are compiled directly into the application.
#

cmake_minimum_required(VERSION 3.20 FATAL_ERROR)

project(mlpack_sandbox-superbuild LANGUAGES C CXX)

include(ExternalProject)

# === Dependency versions ===
set(MLPACK_VERSION     "4.8.0")
set(ARMADILLO_VERSION  "15.8.0")
set(ENSMALLEN_VERSION  "3.11.2")
set(CEREAL_VERSION     "1.3.2")
set(GLFW_VERSION       "3.4")
set(IMGUI_VERSION      "1.93.1")
set(IMPLOT_VERSION     "1.1")

if(NOT DEFINED LIBRARIES_PREFIX)
    set(LIBRARIES_PREFIX ${CMAKE_BINARY_DIR})
endif()

if(NOT DEFINED LIBRARIES_INSTALL_PREFIX)
    set(LIBRARIES_INSTALL_PREFIX ${LIBRARIES_PREFIX}/installed/${CMAKE_SYSTEM_NAME})
endif()

get_property(IS_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT IS_MULTI_CONFIG AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Arguments shared by every CMake-based sub-project.
set(COMMON_CMAKE_ARGS
    -DCMAKE_C_COMPILER:FILEPATH=${CMAKE_C_COMPILER}
    -DCMAKE_CXX_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER}
)
if(NOT IS_MULTI_CONFIG)
    list(APPEND COMMON_CMAKE_ARGS -DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE})
endif()

# Header-only / source-only dependency: download and unpack, nothing else.
function(add_source_dependency name url hash)
    ExternalProject_Add(${name}
        PREFIX                      ${LIBRARIES_PREFIX}/${name}
        URL                         ${url}
        URL_HASH                    SHA256=${hash}
        ${ARGN}
        DOWNLOAD_EXTRACT_TIMESTAMP  TRUE
        UPDATE_DISCONNECTED         TRUE
        CONFIGURE_COMMAND           ""
        BUILD_COMMAND               ""
        INSTALL_COMMAND             ""
    )
endfunction()

add_source_dependency(armadillo
    "https://sourceforge.net/projects/arma/files/armadillo-${ARMADILLO_VERSION}.tar.xz/download"
    84cba6695fa523a7bf9d46bd20d000c4d4f108fbdc15ba45c294d507f5def880
    DOWNLOAD_NAME armadillo-${ARMADILLO_VERSION}.tar.xz
)
add_source_dependency(ensmallen
    "https://github.com/mlpack/ensmallen/archive/refs/tags/${ENSMALLEN_VERSION}.tar.gz"
    e2fb8eef7c5a8e1162774189db3083f78615beeb832e7e053b175fc3003e7ac7
)
add_source_dependency(cereal
    "https://github.com/USCiLab/cereal/archive/refs/tags/v${CEREAL_VERSION}.tar.gz"
    16a7ad9b31ba5880dac55d62b5d6f243c3ebc8d46a3514149e56b5e7ea81f85f
)
add_source_dependency(mlpack
    "https://github.com/mlpack/mlpack/archive/refs/tags/${MLPACK_VERSION}.tar.gz"
    0ab06e5c506c7ed5f072faa4c04477c65624e4a1ff62eee8c0d996ef850ec51c
)
add_source_dependency(imgui
    "https://github.com/ocornut/imgui/archive/refs/tags/v${IMGUI_VERSION}.tar.gz"
    ab054563b427b32d3096a1bd975813d355aaabecfeb537f13cfda9d1dedfe2af
)
add_source_dependency(implot
    "https://github.com/epezent/implot/archive/refs/tags/v${IMPLOT_VERSION}.tar.gz"
    f13e1e111db2df1687e1568644429c2184eb5115867dc76bb0a8bd17a2e72ae8
)

foreach(_dep armadillo ensmallen cereal mlpack imgui implot)
    ExternalProject_Get_Property(${_dep} SOURCE_DIR)
    set(${_dep}_SOURCE_DIR ${SOURCE_DIR})
endforeach()

ExternalProject_Add(glfw
    PREFIX                      ${LIBRARIES_PREFIX}/glfw
    URL                         "https://github.com/glfw/glfw/archive/refs/tags/${GLFW_VERSION}.tar.gz"
    URL_HASH                    SHA256=c038d34200234d071fae9345bc455e4a8f2f544ab60150765d7704e08f3dac01
    DOWNLOAD_EXTRACT_TIMESTAMP  TRUE
    UPDATE_DISCONNECTED         TRUE
    CMAKE_ARGS                  ${COMMON_CMAKE_ARGS}
                                -DCMAKE_INSTALL_PREFIX:PATH=${LIBRARIES_INSTALL_PREFIX}/glfw
                                -DCMAKE_DEBUG_POSTFIX:STRING=d
    CMAKE_CACHE_ARGS            -DGLFW_BUILD_DOCS:BOOL=OFF
                                -DGLFW_BUILD_TESTS:BOOL=OFF
                                -DGLFW_BUILD_EXAMPLES:BOOL=OFF
                                -DGLFW_INSTALL:BOOL=ON
                                -DUSE_MSVC_RUNTIME_LIBRARY_DLL:BOOL=ON
)

ExternalProject_Add(mlpack_sandbox
    PREFIX              ${LIBRARIES_PREFIX}/mlpack_sandbox
    DEPENDS             armadillo ensmallen cereal mlpack glfw imgui implot
    SOURCE_DIR          ${PROJECT_SOURCE_DIR}/../
    CMAKE_ARGS          ${COMMON_CMAKE_ARGS}
    CMAKE_CACHE_ARGS    -DCMAKE_PREFIX_PATH:PATH=${LIBRARIES_INSTALL_PREFIX}/glfw
                        -DMLPACK_INCLUDE_DIR:PATH=${mlpack_SOURCE_DIR}/src
                        -DARMADILLO_INCLUDE_DIR:PATH=${armadillo_SOURCE_DIR}/include
                        -DOPENBLAS_DIR:PATH=${armadillo_SOURCE_DIR}/examples/lib_win64
                        -DENSMALLEN_INCLUDE_DIR:PATH=${ensmallen_SOURCE_DIR}/include
                        -DCEREAL_INCLUDE_DIR:PATH=${cereal_SOURCE_DIR}/include
                        -DIMGUI_PATH:PATH=${imgui_SOURCE_DIR}
                        -DIMPLOT_PATH:PATH=${implot_SOURCE_DIR}
    BUILD_ALWAYS        TRUE
    INSTALL_COMMAND     ""
)
