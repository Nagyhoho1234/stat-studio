# =============================================================================
#  tests/apps/CMakeLists.txt — End-to-end tests for st_app & registered procs
# =============================================================================

st_add_catch2_test(test_apps
    SOURCES test_apps.cpp test_service.cpp test_cli.cpp
    DEPS st_app
    LABELS "apps"
)
target_compile_definitions(test_apps PRIVATE ST_STATCLI_PATH="$<TARGET_FILE:statcli>")
add_dependencies(test_apps statcli)
