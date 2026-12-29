st_add_qt_test(st_ui_tests
    SOURCES test_ui.cpp
    DEPS st_app st_ui Qt6::Widgets Qt6::Svg
    LABELS ui
)
st_add_qt_test(st_ui_render_tests
    SOURCES test_render.cpp
    DEPS st_app st_ui proc_plots_snapstats Qt6::Widgets Qt6::Svg
    LABELS ui
)
st_add_qt_test(st_ui_workflow_tests
    SOURCES test_workflows.cpp
    DEPS st_app st_ui Qt6::Widgets Qt6::Svg
    LABELS ui
)
