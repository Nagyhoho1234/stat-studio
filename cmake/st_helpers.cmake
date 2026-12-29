# =============================================================================
#  st_helpers.cmake — build conventions for StatStudio
#  (aligned with Geostatistics Workbench gw_helpers.cmake for future fusion)
# =============================================================================
include_guard(GLOBAL)

option(ST_WARNINGS_AS_ERRORS "Treat warnings as errors in StatStudio code" ON)

# Embedded debug info (/Z7) avoids shared PDB contention across parallel builds.
if(MSVC AND NOT DEFINED CMAKE_MSVC_DEBUG_INFORMATION_FORMAT)
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
endif()

# Cap concurrent link steps under Ninja to avoid memory spikes.
set(ST_LINK_JOBS 8 CACHE STRING "Maximum concurrent link steps with Ninja (0 = no limit)")
if(ST_LINK_JOBS GREATER 0 AND CMAKE_GENERATOR MATCHES "Ninja")
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS st_link=${ST_LINK_JOBS})
    set(CMAKE_JOB_POOL_LINK st_link)
endif()

# ---- flag targets -----------------------------------------------------------
add_library(st_common_flags INTERFACE)
target_compile_features(st_common_flags INTERFACE cxx_std_23)
# std::thread needs libpthread before glibc 2.34.
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
target_link_libraries(st_common_flags INTERFACE Threads::Threads)
if(MSVC)
    target_compile_options(st_common_flags INTERFACE
        /permissive- /utf-8 /Zc:__cplusplus /Zc:preprocessor /EHsc /bigobj
        $<$<CONFIG:Release,RelWithDebInfo>:/Gy /Gw>)
    target_compile_definitions(st_common_flags INTERFACE
        NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS
        _SILENCE_ALL_CXX23_DEPRECATION_WARNINGS)
endif()

add_library(st_build_flags INTERFACE)
target_link_libraries(st_build_flags INTERFACE st_common_flags)
if(MSVC)
    target_compile_options(st_build_flags INTERFACE /W4 /wd4714
        $<$<BOOL:${ST_WARNINGS_AS_ERRORS}>:/WX>)
else()
    target_compile_options(st_build_flags INTERFACE
        -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
        -Wnon-virtual-dtor -Wold-style-cast -Woverloaded-virtual
        # Specifications name only the members that differ from the defaults.
        -Wno-missing-field-initializers
        $<$<CXX_COMPILER_ID:GNU>:-Wno-free-nonheap-object>  # GCC 16 reports it for temporary lists of strings
        $<$<BOOL:${ST_WARNINGS_AS_ERRORS}>:-Werror>)
endif()
add_library(ST::BuildFlags ALIAS st_build_flags)

# Linked after ST::BuildFlags by the tests: GCC warns inside the macros of Qt Test, and takes a reference into a result
# for one to the temporary key that found it.
add_library(st_test_flags INTERFACE)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(st_test_flags INTERFACE -Wno-conversion -Wno-dangling-reference)
endif()

# Track optional subdirectories that actually exist on disk so st_app can
# auto-link and register every present proc_* library without root edits.
define_property(GLOBAL PROPERTY ST_PRESENT_PROC_LIBS
    BRIEF_DOCS "List of proc_* targets present in this build"
    FULL_DOCS  "Populated by st_add_optional_subdirectory")
set_property(GLOBAL PROPERTY ST_PRESENT_PROC_LIBS "")

function(st_add_optional_subdirectory dir)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${dir}/CMakeLists.txt")
        add_subdirectory("${dir}")
        get_filename_component(_leaf "${dir}" NAME)
        if(_leaf MATCHES "^proc_")
            set_property(GLOBAL APPEND PROPERTY ST_PRESENT_PROC_LIBS "${_leaf}")
        endif()
    endif()
endfunction()

# ---- UTF-8 process code page (Windows) ----------------------------------------
# Narrow paths and argv are then UTF-8 on Windows 10 1903 and later.
set(ST_UTF8_MANIFEST "${CMAKE_CURRENT_LIST_DIR}/utf8.manifest")
function(st_use_utf8_code_page target)
    if(MSVC)
        target_sources(${target} PRIVATE "${ST_UTF8_MANIFEST}")
    endif()
endfunction()

# ---- test registration ------------------------------------------------------
include(CTest)
set(ST_TEST_ENV "OMP_NUM_THREADS=1")

function(st_runtime_dll_dirs out)
    set(_dirs "")
    if(WIN32)
        if(TARGET Qt6::Core)
            get_target_property(_qtcore Qt6::Core IMPORTED_LOCATION_RELEASE)
            if(NOT _qtcore)
                get_target_property(_qtcore Qt6::Core LOCATION)
            endif()
            if(_qtcore)
                get_filename_component(_qtbin "${_qtcore}" DIRECTORY)
                list(APPEND _dirs "${_qtbin}")
            endif()
        endif()
        if(VCPKG_INSTALLED_DIR AND VCPKG_TARGET_TRIPLET AND IS_DIRECTORY "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/bin")
            list(APPEND _dirs "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/bin")
        endif()
    endif()
    set(${out} "${_dirs}" PARENT_SCOPE)
endfunction()

function(st_apply_test_runtime_env)
    st_runtime_dll_dirs(_dirs)
    set(_mods "")
    foreach(_d IN LISTS _dirs)
        list(APPEND _mods "PATH=path_list_prepend:${_d}")
    endforeach()
    if(NOT _mods)
        return()
    endif()
    set(_todo "${CMAKE_SOURCE_DIR}")
    while(_todo)
        list(POP_FRONT _todo _dir)
        get_property(_tests DIRECTORY "${_dir}" PROPERTY TESTS)
        foreach(_t IN LISTS _tests)
            foreach(_m IN LISTS _mods)
                set_property(TEST "${_t}" DIRECTORY "${_dir}" APPEND PROPERTY ENVIRONMENT_MODIFICATION "${_m}")
            endforeach()
        endforeach()
        get_property(_subs DIRECTORY "${_dir}" PROPERTY SUBDIRECTORIES)
        list(APPEND _todo ${_subs})
    endwhile()
endfunction()

# ---- library helper ---------------------------------------------------------
function(st_add_library name)
    cmake_parse_arguments(ARG "" "" "SOURCES;HEADERS;DEPS;PRIVATE_DEPS" ${ARGN})
    if(ARG_SOURCES)
        add_library(${name} STATIC ${ARG_SOURCES} ${ARG_HEADERS})
        target_link_libraries(${name} PRIVATE ST::BuildFlags)
        target_link_libraries(${name} PUBLIC st_common_flags ${ARG_DEPS})
        target_include_directories(${name} PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
        target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    else()
        add_library(${name} INTERFACE ${ARG_HEADERS})
        target_link_libraries(${name} INTERFACE st_common_flags ${ARG_DEPS})
        target_include_directories(${name} INTERFACE
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
    endif()
    if(ARG_PRIVATE_DEPS)
        target_link_libraries(${name} PRIVATE ${ARG_PRIVATE_DEPS})
    endif()
    add_library(ST::${name} ALIAS ${name})
endfunction()

# ---- Catch2 test helper -----------------------------------------------------
function(st_add_catch2_test name)
    cmake_parse_arguments(ARG "" "WORKING_DIRECTORY" "SOURCES;DEPS;LABELS" ${ARGN})
    if(NOT TARGET Catch2::Catch2WithMain)
        message(STATUS "[st] Catch2 not found; skipping test ${name}")
        return()
    endif()
    add_executable(${name} ${ARG_SOURCES})
    target_link_libraries(${name} PRIVATE ST::BuildFlags st_test_flags Catch2::Catch2WithMain ${ARG_DEPS})
    if(NOT ARG_WORKING_DIRECTORY)
        set(ARG_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    if(COMMAND catch_discover_tests)
        st_runtime_dll_dirs(_dl)
        catch_discover_tests(${name}
            TEST_PREFIX "${name}:"
            DL_PATHS ${_dl}
            TEST_LIST ${name}_TESTS
            PROPERTIES ENVIRONMENT "${ST_TEST_ENV}" SKIP_RETURN_CODE 4
            WORKING_DIRECTORY "${ARG_WORKING_DIRECTORY}"
            DISCOVERY_MODE PRE_TEST)
        if(ARG_LABELS)
            set(_f "${CMAKE_CURRENT_BINARY_DIR}/${name}_labels.cmake")
            file(WRITE "${_f}"
                "string(ASCII 2 _o)\nstring(ASCII 3 _c)\n"
                "foreach(_t IN LISTS ${name}_TESTS)\n"
                "  string(REPLACE \"\${_o}\" \"[\" _t \"\${_t}\")\n"
                "  string(REPLACE \"\${_c}\" \"]\" _t \"\${_t}\")\n"
                "  set_tests_properties(\"\${_t}\" PROPERTIES LABELS \"${ARG_LABELS}\")\n"
                "endforeach()\n")
            set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${_f}")
        endif()
    else()
        add_test(NAME ${name} COMMAND ${name} WORKING_DIRECTORY "${ARG_WORKING_DIRECTORY}")
        set_tests_properties(${name} PROPERTIES ENVIRONMENT "${ST_TEST_ENV}" SKIP_RETURN_CODE 4)
        if(ARG_LABELS)
            set_tests_properties(${name} PROPERTIES LABELS "${ARG_LABELS}")
        endif()
    endif()
endfunction()

# ---- Qt test helper ---------------------------------------------------------
function(st_add_qt_test name)
    cmake_parse_arguments(ARG "" "" "SOURCES;DEPS;LABELS" ${ARGN})
    if(NOT TARGET Qt6::Test)
        message(STATUS "[st] Qt6::Test not found; skipping test ${name}")
        return()
    endif()
    add_executable(${name} ${ARG_SOURCES})
    set_target_properties(${name} PROPERTIES AUTOMOC ON)
    target_link_libraries(${name} PRIVATE ST::BuildFlags st_test_flags Qt6::Test ${ARG_DEPS})
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES ENVIRONMENT "${ST_TEST_ENV};QT_QPA_PLATFORM=offscreen")
    if(ARG_LABELS)
        set_tests_properties(${name} PROPERTIES LABELS "${ARG_LABELS}")
    endif()
endfunction()
