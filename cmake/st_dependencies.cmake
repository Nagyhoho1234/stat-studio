# Third-party dependencies for StatStudio.
include_guard(GLOBAL)

find_package(nlohmann_json CONFIG REQUIRED)
find_package(Catch2 3 CONFIG QUIET)
if(TARGET Catch2::Catch2)
    include(Catch OPTIONAL)
endif()

find_package(Eigen3 CONFIG REQUIRED)
# Wrap Eigen3 include directories as SYSTEM so MSVC /W4 /WX stays clean.
if(TARGET Eigen3::Eigen)
    get_target_property(_eigen_inc Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
    if(_eigen_inc)
        set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_eigen_inc}")
    endif()
endif()

find_package(boost_math CONFIG REQUIRED)
if(TARGET Boost::math)
    get_target_property(_bm_inc Boost::math INTERFACE_INCLUDE_DIRECTORIES)
    if(_bm_inc)
        set_target_properties(Boost::math PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_bm_inc}")
    endif()
endif()

find_package(FastFloat CONFIG REQUIRED)
if(TARGET FastFloat::fast_float)
    get_target_property(_ff_inc FastFloat::fast_float INTERFACE_INCLUDE_DIRECTORIES)
    if(_ff_inc)
        set_target_properties(FastFloat::fast_float PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_ff_inc}")
    endif()
endif()

find_package(tinyxml2 CONFIG REQUIRED)
if(TARGET tinyxml2::tinyxml2)
    get_target_property(_tx_inc tinyxml2::tinyxml2 INTERFACE_INCLUDE_DIRECTORIES)
    if(_tx_inc)
        set_target_properties(tinyxml2::tinyxml2 PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_tx_inc}")
    endif()
endif()

if(ST_CONTRACTS_ONLY)
    message(STATUS "[st] ST_CONTRACTS_ONLY: skipping Qt6")
    return()
endif()

if(ST_BUILD_GUI)
    find_package(Qt6 6.5 REQUIRED COMPONENTS Core Gui Widgets Charts Svg PrintSupport OpenGL Test)
else()
    find_package(Qt6 6.5 REQUIRED COMPONENTS Core Test)
endif()

# Qt 6.8 links the AGL framework but never uses it. Newer macOS SDKs no longer
# contain it, while find_library still finds the copy in the running system, so
# drop it from the link line on every macOS version.
if(APPLE AND TARGET WrapOpenGL::WrapOpenGL)
    get_target_property(_gl_libs WrapOpenGL::WrapOpenGL INTERFACE_LINK_LIBRARIES)
    if(_gl_libs)
        list(FILTER _gl_libs EXCLUDE REGEX "AGL")
        set_target_properties(WrapOpenGL::WrapOpenGL PROPERTIES INTERFACE_LINK_LIBRARIES "${_gl_libs}")
    endif()
endif()
set(CMAKE_AUTOMOC OFF)
