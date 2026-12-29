# =============================================================================
#  libs/st_ui/CMakeLists.txt — Qt 6 Widgets/Charts/SVG desktop UI library
# =============================================================================

st_add_library(st_ui
    HEADERS
        include/st/ui/prompts.hpp
        include/st/ui/look.hpp
        include/st/ui/job_runner.hpp
        include/st/ui/image_pane.hpp
        include/st/ui/plot_canvas_widget.hpp
        include/st/ui/databook_widget.hpp
        include/st/ui/procedure_dialogs.hpp
        include/st/ui/analysis_window.hpp
        include/st/ui/tool_widgets.hpp
        include/st/ui/main_window.hpp
    SOURCES
        src/prompts.cpp
        src/look.cpp
        src/job_runner.cpp
        src/image_pane.cpp
        src/plot_canvas_widget.cpp
        src/databook_widget.cpp
        src/procedure_dialogs.cpp
        src/analysis_window.cpp
        src/tool_widgets.cpp
        src/main_window.cpp
    DEPS
        st_app
        Qt6::Widgets
        Qt6::Charts
        Qt6::Svg
        Qt6::PrintSupport
)

set_target_properties(st_ui PROPERTIES AUTOMOC ON)
