# =============================================================================
#  libs/st_app/CMakeLists.txt — Application service layer
#  Auto-links and registers every present proc_* domain library.
# =============================================================================

st_add_library(st_app
    HEADERS
        include/st/app/app_service.hpp
    SOURCES
        src/app_service.cpp
    DEPS
        st_core
        st_model
        st_engine
        st_expr
        st_io
        st_xmlscript
        st_gw_bridge
)

get_property(_st_proc_libs GLOBAL PROPERTY ST_PRESENT_PROC_LIBS)
foreach(_lib IN LISTS _st_proc_libs)
    if(TARGET ${_lib})
        target_link_libraries(st_app PRIVATE ${_lib})
        string(TOUPPER "${_lib}" _upper_lib)
        target_compile_definitions(st_app PRIVATE "ST_HAS_${_upper_lib}=1")
    endif()
endforeach()
