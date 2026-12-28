# =============================================================================
#  tests/CMakeLists.txt — pre-registered optional test subdirectories
# =============================================================================
st_add_optional_subdirectory(contracts)
st_add_optional_subdirectory(st_math)

if(ST_CONTRACTS_ONLY)
    return()
endif()

st_add_optional_subdirectory(st_expr)
st_add_optional_subdirectory(st_io)
st_add_optional_subdirectory(st_xmlscript)
st_add_optional_subdirectory(gw_bridge)
if(ST_BUILD_GUI)
    st_add_optional_subdirectory(ui)
endif()

st_add_optional_subdirectory(proc_describe)
st_add_optional_subdirectory(proc_compare)
st_add_optional_subdirectory(proc_relate)
st_add_optional_subdirectory(proc_spc)
st_add_optional_subdirectory(proc_forecast_life)
st_add_optional_subdirectory(proc_doe)
st_add_optional_subdirectory(proc_plots_snapstats)

st_add_optional_subdirectory(apps)
