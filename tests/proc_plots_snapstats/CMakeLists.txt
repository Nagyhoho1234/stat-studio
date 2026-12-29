st_add_catch2_test(proc_plots_snapstats_tests
    SOURCES test_plots_snapstats.cpp test_plots_regressions.cpp test_script_exec.cpp test_maps.cpp
    DEPS proc_plots_snapstats
    LABELS proc_plots_snapstats
)
target_sources(proc_plots_snapstats_tests PRIVATE test_statlet_kriging.cpp)
