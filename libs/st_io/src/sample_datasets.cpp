#include "st/io/sample_datasets.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace st::io {

namespace {

using st::core::ErrorCode;
using st::core::Result;
using st::core::make_error;
using st::model::Column;
using st::model::Datasheet;

constexpr double kTwoPi = 6.28318530717958647692;

// Deterministic SplitMix64 PRNG so datasets are identical across platforms.
class DetRng {
public:
    explicit DetRng(uint64_t seed) noexcept : state_(seed) {}

    [[nodiscard]] uint64_t next_u64() noexcept {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    [[nodiscard]] double uniform01() noexcept {
        // Strictly in (0, 1) to avoid log(0) in Box-Muller / Weibull.
        const uint64_t bits = next_u64() >> 11;
        return (static_cast<double>(bits) + 0.5) * (1.0 / 9007199254740992.0);
    }

    [[nodiscard]] double normal(double mean = 0.0, double sd = 1.0) noexcept {
        const double u1 = uniform01();
        const double u2 = uniform01();
        const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
        return mean + sd * z;
    }

    [[nodiscard]] double weibull(double shape, double scale) noexcept {
        const double u = uniform01();
        return scale * std::pow(-std::log(u), 1.0 / shape);
    }

    [[nodiscard]] int poisson(double lambda) noexcept {
        const double limit = std::exp(-lambda);
        double prod = 1.0;
        int k = 0;
        do {
            ++k;
            prod *= uniform01();
        } while (prod > limit && k < 100);
        return k - 1;
    }

private:
    uint64_t state_;
};

[[nodiscard]] double round_to(double v, double factor) noexcept {
    return std::round(v * factor) / factor;
}

[[nodiscard]] std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] Datasheet make_bodytemp() {
    DetRng rng(0xB0D77E99ULL);
    constexpr std::size_t n = 130;
    std::vector<double> temp;
    std::vector<std::string> gender;
    std::vector<double> hr;
    temp.reserve(n);
    gender.reserve(n);
    hr.reserve(n);

    for (std::size_t i = 0; i < n; ++i) {
        const bool is_female = (i >= n / 2);
        const double t_mean = is_female ? 98.39 : 98.10;
        const double t_sd = is_female ? 0.74 : 0.70;
        const double t = round_to(rng.normal(t_mean, t_sd), 10.0);
        const double hr_val = std::clamp(
            std::round(rng.normal(73.7 + 2.4 * (t - 98.25) + (is_female ? 0.8 : -0.8), 6.5)),
            55.0, 96.0);
        temp.push_back(t);
        gender.emplace_back(is_female ? "Female" : "Male");
        hr.push_back(hr_val);
    }

    Datasheet ds("bodytemp");
    ds.add_column(Column::make_numeric("Temperature", std::move(temp),
                                       "Body temperature", "degF"));
    ds.add_column(Column::make_text("Gender", std::move(gender),
                                    "Subject gender"));
    ds.add_column(Column::make_numeric("HeartRate", std::move(hr),
                                       "Resting heart rate", "bpm"));
    return ds;
}

[[nodiscard]] Datasheet make_cars() {
    DetRng rng(0xCA550060ULL);
    constexpr std::size_t n = 60;
    constexpr std::array<const char*, 6> dom_makes{"Ford", "Chevrolet", "Dodge", "Buick", "Jeep", "Cadillac"};
    constexpr std::array<const char*, 6> imp_makes{"Toyota", "Honda", "Subaru", "Mazda", "BMW", "Hyundai"};
    constexpr std::array<const char*, 5> types{"Compact", "Sedan", "SUV", "Truck", "Sport"};

    std::vector<std::string> make, type, domestic;
    std::vector<double> mpg, weight, hp, price;
    make.reserve(n); type.reserve(n); domestic.reserve(n);
    mpg.reserve(n); weight.reserve(n); hp.reserve(n); price.reserve(n);

    for (std::size_t i = 0; i < n; ++i) {
        const bool is_dom = (i % 2 == 0);
        const std::size_t ti = i % types.size();
        const std::string t_name = types[ti];
        const std::string m_name = is_dom ? dom_makes[(i / 2) % dom_makes.size()]
                                          : imp_makes[(i / 2) % imp_makes.size()];

        double base_wt = 3000.0;
        double base_hp = 160.0;
        double base_pr = 26000.0;
        switch (ti) {
            case 0: base_wt = 2650.0; base_hp = 135.0; base_pr = 21000.0; break; // Compact
            case 1: base_wt = 3250.0; base_hp = 185.0; base_pr = 29000.0; break; // Sedan
            case 2: base_wt = 4150.0; base_hp = 250.0; base_pr = 38500.0; break; // SUV
            case 3: base_wt = 4650.0; base_hp = 305.0; base_pr = 43000.0; break; // Truck
            case 4: base_wt = 3400.0; base_hp = 330.0; base_pr = 46500.0; break; // Sport
            default: break;
        }

        const double wt = std::round(rng.normal(base_wt + (is_dom ? 140.0 : -110.0), 190.0));
        const double h = std::max(95.0, std::round(rng.normal(base_hp + (wt - base_wt) * 0.04, 18.0)));
        const double m = std::clamp(
            round_to(48.0 - 0.0052 * wt - 0.025 * h + (is_dom ? -1.1 : 1.3) + rng.normal(0.0, 1.8), 10.0),
            12.0, 48.0);
        const double pr = std::max(
            15000.0,
            std::round((base_pr + (h - base_hp) * 95.0 + (is_dom ? -1200.0 : 1400.0) +
                        rng.normal(0.0, 2200.0)) / 100.0) * 100.0);

        make.push_back(m_name);
        type.push_back(t_name);
        mpg.push_back(m);
        weight.push_back(wt);
        hp.push_back(h);
        price.push_back(pr);
        domestic.emplace_back(is_dom ? "Yes" : "No");
    }

    Datasheet ds("cars");
    ds.add_column(Column::make_text("Make", std::move(make), "Manufacturer"));
    ds.add_column(Column::make_text("Type", std::move(type), "Vehicle class"));
    ds.add_column(Column::make_numeric("MPG", std::move(mpg), "Fuel economy", "mpg"));
    ds.add_column(Column::make_numeric("Weight", std::move(weight), "Curb weight", "lb"));
    ds.add_column(Column::make_numeric("Horsepower", std::move(hp), "Engine power", "hp"));
    ds.add_column(Column::make_numeric("Price", std::move(price), "MSRP", "USD"));
    ds.add_column(Column::make_text("Domestic", std::move(domestic), "Domestic brand"));
    return ds;
}

[[nodiscard]] Datasheet make_process() {
    DetRng rng(0x5BC100AAULL);
    constexpr std::size_t n_subgroups = 20;
    constexpr std::size_t n_samples = 5;
    constexpr std::size_t n = n_subgroups * n_samples;

    std::vector<double> subgroup, sample, meas, defects, inspected;
    subgroup.reserve(n); sample.reserve(n); meas.reserve(n);
    defects.reserve(n); inspected.reserve(n);

    for (std::size_t sg = 1; sg <= n_subgroups; ++sg) {
        const double shift = (sg == 15 || sg == 16) ? 1.45 : 0.0;
        const double defect_rate = (sg == 15 || sg == 16) ? 4.8 : 1.8;
        for (std::size_t sp = 1; sp <= n_samples; ++sp) {
            double val = rng.normal(50.0 + shift, 0.45);
            if (sg == 10 && sp == 3) {
                val = 52.15;  // Special-cause outlier for SPC testing
            }
            const double insp = 50.0 + static_cast<double>((sg + sp) % 5);
            const double def = static_cast<double>(rng.poisson(defect_rate));

            subgroup.push_back(static_cast<double>(sg));
            sample.push_back(static_cast<double>(sp));
            meas.push_back(round_to(val, 1000.0));
            defects.push_back(def);
            inspected.push_back(insp);
        }
    }

    Datasheet ds("process");
    ds.add_column(Column::make_numeric("Subgroup", std::move(subgroup), "Subgroup ID"));
    ds.add_column(Column::make_numeric("Sample", std::move(sample), "Sample within subgroup"));
    ds.add_column(Column::make_numeric("Measurement", std::move(meas), "Critical dimension", "mm"));
    ds.add_column(Column::make_numeric("Defects", std::move(defects), "Defect count"));
    ds.add_column(Column::make_numeric("Inspected", std::move(inspected), "Units inspected"));
    return ds;
}

[[nodiscard]] Datasheet make_reactor_doe() {
    DetRng rng(0xD0E16F00ULL);
    // 2^3 full factorial with 2 replicates = 16 runs.
    std::vector<double> temp, pressure, catalyst, yield, purity;
    temp.reserve(16); pressure.reserve(16); catalyst.reserve(16);
    yield.reserve(16); purity.reserve(16);

    for (int rep = 0; rep < 2; ++rep) {
        for (int c_idx = 0; c_idx < 2; ++c_idx) {
            for (int p_idx = 0; p_idx < 2; ++p_idx) {
                for (int t_idx = 0; t_idx < 2; ++t_idx) {
                    const double xt = t_idx == 0 ? -1.0 : 1.0;
                    const double xp = p_idx == 0 ? -1.0 : 1.0;
                    const double xc = c_idx == 0 ? -1.0 : 1.0;

                    const double t_val = t_idx == 0 ? 150.0 : 190.0;
                    const double p_val = p_idx == 0 ? 2.0 : 4.0;
                    const double c_val = c_idx == 0 ? 0.5 : 1.5;

                    // Strong main effects (Temp, Catalyst), moderate Pressure, clear Temp*Catalyst interaction.
                    const double y_true = 79.0 + 6.5 * xt + 2.2 * xp + 4.8 * xc - 3.4 * xt * xc;
                    const double pur_true = 93.5 - 1.4 * xt + 1.8 * xp + 0.9 * xc + 0.6 * xt * xp;

                    temp.push_back(t_val);
                    pressure.push_back(p_val);
                    catalyst.push_back(c_val);
                    yield.push_back(round_to(y_true + rng.normal(0.0, 1.1), 100.0));
                    purity.push_back(round_to(std::clamp(pur_true + rng.normal(0.0, 0.45), 80.0, 99.9), 100.0));
                }
            }
        }
    }

    Datasheet ds("reactor_doe");
    ds.add_column(Column::make_numeric("Temp", std::move(temp), "Reactor temperature", "degC"));
    ds.add_column(Column::make_numeric("Pressure", std::move(pressure), "Operating pressure", "bar"));
    ds.add_column(Column::make_numeric("Catalyst", std::move(catalyst), "Catalyst loading", "wt%"));
    ds.add_column(Column::make_numeric("Yield", std::move(yield), "Reaction yield", "%"));
    ds.add_column(Column::make_numeric("Purity", std::move(purity), "Product purity", "%"));
    return ds;
}

[[nodiscard]] Datasheet make_airline_ts() {
    DetRng rng(0xA1711E60ULL);
    constexpr std::array<const char*, 12> months{
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    };
    constexpr std::array<double, 12> seasonal{
        0.90, 0.87, 0.99, 0.97, 1.00, 1.13,
        1.25, 1.23, 1.04, 0.92, 0.82, 0.88
    };

    constexpr std::size_t n = 60;
    std::vector<double> period, passengers;
    std::vector<std::string> season;
    period.reserve(n); passengers.reserve(n); season.reserve(n);

    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t m = i % 12;
        const double trend = 120.0 + 4.2 * static_cast<double>(i);
        const double val = std::max(80.0, std::round(trend * seasonal[m] + rng.normal(0.0, 6.5)));
        period.push_back(static_cast<double>(i + 1));
        passengers.push_back(val);
        season.emplace_back(months[m]);
    }

    Datasheet ds("airline_ts");
    ds.add_column(Column::make_numeric("Period", std::move(period), "Month index"));
    ds.add_column(Column::make_numeric("Passengers", std::move(passengers), "Monthly passengers", "thousands"));
    ds.add_column(Column::make_text("Season", std::move(season), "Calendar month"));
    return ds;
}

[[nodiscard]] Datasheet make_weibull_life() {
    DetRng rng(0xBE1B0115ULL);
    constexpr std::size_t n = 50;
    constexpr std::array<double, 3> stress_levels{1.0, 1.5, 2.0};
    constexpr std::array<const char*, 3> batches{"B1", "B2", "B3"};

    std::vector<double> ftime, censored, stress;
    std::vector<std::string> batch;
    ftime.reserve(n); censored.reserve(n); stress.reserve(n); batch.reserve(n);

    for (std::size_t i = 0; i < n; ++i) {
        const double s = stress_levels[i % stress_levels.size()];
        const double scale = 1800.0 * std::pow(s, -1.6);
        const double shape = 2.2;
        double t = rng.weibull(shape, scale);
        const double censor_limit = 1600.0 / s;
        double cens = 0.0;
        if (t > censor_limit) {
            t = censor_limit;
            cens = 1.0;
        }
        ftime.push_back(round_to(std::max(5.0, t), 10.0));
        censored.push_back(cens);
        stress.push_back(s);
        batch.emplace_back(batches[(i / 3) % batches.size()]);
    }

    Datasheet ds("weibull_life");
    ds.add_column(Column::make_numeric("FailureTime", std::move(ftime), "Observed lifetime", "hours"));
    ds.add_column(Column::make_numeric("Censored", std::move(censored), "0 = failed, 1 = right-censored"));
    ds.add_column(Column::make_numeric("Stress", std::move(stress), "Relative stress level"));
    ds.add_column(Column::make_text("Batch", std::move(batch), "Manufacturing batch"));
    return ds;
}

[[nodiscard]] Datasheet make_iris() {
    DetRng rng(0x18150060ULL);
    struct SpeciesSpec {
        const char* name;
        double sl_mu, sl_sd;
        double sw_mu, sw_sd;
        double pl_mu, pl_sd;
        double pw_mu, pw_sd;
    };
    constexpr std::array<SpeciesSpec, 3> specs{{
        {"setosa",     5.01, 0.35, 3.43, 0.38, 1.46, 0.17, 0.25, 0.10},
        {"versicolor", 5.94, 0.51, 2.77, 0.31, 4.26, 0.47, 1.33, 0.20},
        {"virginica",  6.59, 0.63, 2.97, 0.32, 5.55, 0.55, 2.03, 0.27}
    }};

    constexpr std::size_t per_species = 20;
    constexpr std::size_t n = per_species * specs.size();
    std::vector<double> sl, sw, pl, pw;
    std::vector<std::string> species;
    sl.reserve(n); sw.reserve(n); pl.reserve(n); pw.reserve(n); species.reserve(n);

    for (const auto& sp : specs) {
        for (std::size_t i = 0; i < per_species; ++i) {
            const double z = rng.normal(0.0, 1.0);
            sl.push_back(round_to(std::max(4.0, sp.sl_mu + sp.sl_sd * (0.65 * z + 0.76 * rng.normal())), 10.0));
            sw.push_back(round_to(std::max(2.0, sp.sw_mu + sp.sw_sd * (0.35 * z + 0.94 * rng.normal())), 10.0));
            pl.push_back(round_to(std::max(1.0, sp.pl_mu + sp.pl_sd * (0.75 * z + 0.66 * rng.normal())), 10.0));
            pw.push_back(round_to(std::max(0.1, sp.pw_mu + sp.pw_sd * (0.70 * z + 0.71 * rng.normal())), 10.0));
            species.emplace_back(sp.name);
        }
    }

    Datasheet ds("iris");
    ds.add_column(Column::make_numeric("SepalLen", std::move(sl), "Sepal length", "cm"));
    ds.add_column(Column::make_numeric("SepalWid", std::move(sw), "Sepal width", "cm"));
    ds.add_column(Column::make_numeric("PetalLen", std::move(pl), "Petal length", "cm"));
    ds.add_column(Column::make_numeric("PetalWid", std::move(pw), "Petal width", "cm"));
    ds.add_column(Column::make_text("Species", std::move(species), "Iris species"));
    return ds;
}

}  // namespace

// All sets are generated by DetRng. "Simulated" comes first because lists may cut the text.
std::vector<SampleDatasetInfo> list_sample_datasets() {
    return {
        {"bodytemp",     "Simulated body temperature, gender and heart rate", 130, 3},
        {"cars",         "Simulated cars: fuel economy, weight, horsepower, price and origin", 60, 7},
        {"process",      "Simulated process subgroups, measurements and defect counts", 100, 5},
        {"reactor_doe",  "Simulated 2^3 replicated reactor experiment (Temp, Pressure, Catalyst)", 16, 5},
        {"airline_ts",   "Simulated monthly passengers with trend and seasonality", 60, 3},
        {"weibull_life", "Simulated right-censored life test across stress levels", 50, 4},
        {"iris",         "Simulated iris-like flowers of three species (not Fisher's data)", 60, 5}
    };
}

Result<Datasheet> load_sample_dataset(std::string_view name) {
    const std::string key = to_lower_ascii(name);
    if (key == "bodytemp")     return make_bodytemp();
    if (key == "cars")         return make_cars();
    if (key == "process")      return make_process();
    if (key == "reactor_doe")  return make_reactor_doe();
    if (key == "airline_ts")   return make_airline_ts();
    if (key == "weibull_life") return make_weibull_life();
    if (key == "iris")         return make_iris();

    return make_error(ErrorCode::FileNotFound,
                      "Unknown sample dataset: " + std::string(name),
                      "Available: bodytemp, cars, process, reactor_doe, airline_ts, weibull_life, iris");
}

}  // namespace st::io
