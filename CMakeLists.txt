# =============================================================================
#  StatStudio — root build (fusion-compatible with Geostatistics Workbench)
# =============================================================================
cmake_minimum_required(VERSION 3.28)
project(StatStudio VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

option(ST_BUILD_GUI "Build the Qt Widgets/Charts GUI (st_ui, apps/stat_studio)" ON)
option(ST_BUILD_TESTS "Build tests" ON)
option(ST_CONTRACTS_ONLY "Build only core contracts and contract tests" OFF)
if(ST_CONTRACTS_ONLY)
    set(ST_BUILD_GUI OFF CACHE BOOL "" FORCE)
endif()

include(st_helpers)
include(st_dependencies)

# ---- libraries (pre-registered optional subdirectories) ---------------------
add_subdirectory(libs)

# ---- applications -----------------------------------------------------------
if(NOT ST_CONTRACTS_ONLY)
    st_add_optional_subdirectory(apps/statcli)
    if(ST_BUILD_GUI)
        st_add_optional_subdirectory(apps/stat_studio)
    endif()
endif()

# ---- tests ------------------------------------------------------------------
if(ST_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
if(BUILD_TESTING)
    st_apply_test_runtime_env()
endif()

# ---- install rules and CPack packaging --------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/st_install.cmake")
    include(st_install)
endif()
