# =============================================================================
#  tests/apps/CMakeLists.txt — End-to-end tests for st_app & registered procs
# =============================================================================

st_add_catch2_test(test_apps
    SOURCES test_apps.cpp
    DEPS st_app
    LABELS "apps"
)
