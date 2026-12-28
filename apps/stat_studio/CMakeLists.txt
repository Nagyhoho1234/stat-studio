# =============================================================================
#  apps/stat_studio/CMakeLists.txt — StatStudio Qt 6 Desktop Application
# =============================================================================

add_executable(StatStudio
    src/main.cpp
)
target_link_libraries(StatStudio PRIVATE
    ST::BuildFlags
    st_app
    st_ui
    Qt6::Widgets
)
if(WIN32)
    set_target_properties(StatStudio PROPERTIES WIN32_EXECUTABLE OFF)
endif()
