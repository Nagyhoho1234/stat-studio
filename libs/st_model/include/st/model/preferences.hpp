#pragma once
// =============================================================================
//  st/model/preferences.hpp — SystemPreferences & GraphicsProfile
// =============================================================================

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace st::model {

struct GraphicsProfile {
    std::string id{"Default"};
    std::string background_color{"#FFFFFF"};
    std::string plot_area_color{"#FFFFFF"};
    std::string grid_color{"#E2E8F0"};
    std::string axis_color{"#1E293B"};
    std::string text_color{"#0F172A"};
    std::string font_family{"Segoe UI"};
    int title_font_size{13};
    int axis_font_size{10};
    int label_font_size{9};
    bool show_grid_x{true};
    bool show_grid_y{true};
    bool show_legend{true};
    std::vector<std::string> palette{
        "#2563EB", "#DC2626", "#16A34A", "#D97706",
        "#7C3AED", "#0891B2", "#DB2777", "#65A30D"
    };
    double default_line_width{2.0};
    double default_point_size{5.0};

    [[nodiscard]] nlohmann::json to_json() const;
    static GraphicsProfile from_json(const nlohmann::json& j);
};

struct SystemPreferences {
    int significant_digits{6};
    double confidence_level{95.0};
    double alpha{0.05};
    bool sort_variable_names{false};
    int max_table_rows{500};
    double trimmed_mean_percent{5.0};
    double winsorized_percent{5.0};
    int default_bins{0};  // 0 = auto (Sturges / Freedman-Diaconis)
    bool use_scientific_notation{false};
    std::string decimal_separator{"."};
    std::string missing_display{""};
    std::array<std::string, 12> toolbar_shortcuts{
        "ONEVAR", "TWOSAM", "MULTSAM", "SREG",
        "MREG", "ONEWAY", "DISTFIT", "CAPABILITY1",
        "XBARRCHART", "XYPLOT", "MATRIXPLOT", "TSFORECAST"
    };
    GraphicsProfile graphics_profile;
    std::uint64_t random_seed{0};  // 0 = a new seed each run; otherwise results are reproducible

    [[nodiscard]] nlohmann::json to_json() const;
    static SystemPreferences from_json(const nlohmann::json& j);
};

}  // namespace st::model
