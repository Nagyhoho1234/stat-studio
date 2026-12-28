# =============================================================================
#  apps/statcli/CMakeLists.txt — Headless CLI for StatStudio
# =============================================================================

add_executable(statcli
    src/main.cpp
)
target_link_libraries(statcli PRIVATE ST::BuildFlags st_app)
