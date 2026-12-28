st_add_qt_test(st_ui_tests
    SOURCES test_ui.cpp
    DEPS st_app st_ui Qt6::Widgets Qt6::Svg
    LABELS ui
)
