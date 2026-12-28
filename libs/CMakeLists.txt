# =============================================================================
#  libs/CMakeLists.txt — pre-registered optional subdirectories
#  Parallel workstreams add their own CMakeLists.txt inside their own folder;
#  this file never needs to be edited during parallel waves.
# =============================================================================

# Wave 0: Locked contracts & shared math
st_add_optional_subdirectory(st_core)
st_add_optional_subdirectory(st_model)
st_add_optional_subdirectory(st_engine)
st_add_optional_subdirectory(st_math)

if(ST_CONTRACTS_ONLY)
    return()
endif()

# Wave 1: Core platform libraries
st_add_optional_subdirectory(st_expr)
st_add_optional_subdirectory(st_io)
st_add_optional_subdirectory(st_xmlscript)
st_add_optional_subdirectory(st_gw_bridge)

# Wave 2: Procedure domain packs (Batch 1)
st_add_optional_subdirectory(proc_describe)
st_add_optional_subdirectory(proc_compare)
st_add_optional_subdirectory(proc_relate)
st_add_optional_subdirectory(proc_spc)

# Wave 3: Procedure domain packs (Batch 2)
st_add_optional_subdirectory(proc_forecast_life)
st_add_optional_subdirectory(proc_doe)
st_add_optional_subdirectory(proc_plots_snapstats)

# Wave 3D: Application service layer & Qt 6 UI
st_add_optional_subdirectory(st_app)
if(ST_BUILD_GUI)
    st_add_optional_subdirectory(st_ui)
endif()
