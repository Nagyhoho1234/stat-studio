st_add_catch2_test(proc_describe_tests
    SOURCES test_describe.cpp test_describe_spec.cpp test_describe_robust.cpp
            test_describe_extended.cpp test_describe_gaps.cpp
    DEPS proc_describe
    LABELS proc_describe
)
