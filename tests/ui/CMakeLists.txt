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
st_add_qt_test(st_ui_desktop_tests
    SOURCES test_desktop.cpp
    DEPS st_app st_ui Qt6::Widgets Qt6::Svg
    LABELS ui
)
st_add_qt_test(st_ui_r_tests
    SOURCES test_r_scripts.cpp
    DEPS st_app st_ui Qt6::Widgets Qt6::Svg
    LABELS ui
)
if(TARGET st_ui_r_tests)
    # ctest then lists the test as skipped, not as passed.
    set_tests_properties(st_ui_r_tests PROPERTIES SKIP_REGULAR_EXPRESSION "R is not installed")
endif()
# The windows again on small and magnified screens. Sizes are in pixels, without the
# task bar: 1366x768 at 100 %, full HD at 150 %, 2732x1536 at 200 %, 4K at 300 %.
if(TARGET st_ui_desktop_tests)
    if(WIN32)  # without this the offscreen platform has no fonts and texts have no size
        set(_fonts "QT_QPA_FONTDIR=$ENV{SystemRoot}\\Fonts;")
        set_tests_properties(st_ui_desktop_tests PROPERTIES
            ENVIRONMENT "${_fonts}${ST_TEST_ENV};QT_QPA_PLATFORM=offscreen")
    endif()
    foreach(_screen IN ITEMS "1;1366;720" "1.5;1920;1008" "2;2732;1440" "3;3840;2016")
        list(GET _screen 0 _scale)
        list(GET _screen 1 _width)
        list(GET _screen 2 _height)
        set(_dir "${CMAKE_CURRENT_BINARY_DIR}/screen_${_scale}")
        file(WRITE "${_dir}/screen.json"
            "{\"screens\": [{\"name\": \"test\", \"x\": 0, \"y\": 0, \"width\": ${_width}, \"height\": ${_height}}]}\n")
        add_test(NAME st_ui_screen_${_scale}
            COMMAND st_ui_desktop_tests -maxwarnings 0 dialogsFitTheScreen windowsFitTheScreen
            WORKING_DIRECTORY "${_dir}")
        set_tests_properties(st_ui_screen_${_scale} PROPERTIES LABELS ui
            ENVIRONMENT "${_fonts}${ST_TEST_ENV};QT_QPA_PLATFORM=offscreen:configfile=screen.json;QT_SCALE_FACTOR=${_scale}")
    endforeach()
endif()
