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
st_use_utf8_code_page(StatStudio)
# No console window; main() attaches to the parent's console for --self-test.
set_target_properties(StatStudio PROPERTIES WIN32_EXECUTABLE ON)
set_target_properties(StatStudio PROPERTIES
    MACOSX_BUNDLE ON
    MACOSX_BUNDLE_BUNDLE_NAME "StatStudio"
    MACOSX_BUNDLE_GUI_IDENTIFIER "org.statstudio.StatStudio"
    MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}"
    MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}")
