#pragma once
// =============================================================================
//  st/model/json_util.hpp — type-checked reads from JSON written by StatStudio
//
//  nlohmann's value() throws when a key is null or has the wrong type. These helpers treat a
//  missing or null key as "use the fallback"; for a value of the wrong type json_field throws
//  std::invalid_argument naming the key, and json_field_or returns the fallback.
// =============================================================================

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace st::model {

namespace detail {
template <typename T> struct is_vector : std::false_type {};
template <typename T> struct is_vector<std::vector<T>> : std::true_type {};
}  // namespace detail

template <typename T>
[[nodiscard]] std::optional<T> json_convert(const nlohmann::json& v) {
    if constexpr (std::is_same_v<T, bool>) {
        if (v.is_boolean()) return v.get<bool>();
    } else if constexpr (std::is_integral_v<T>) {
        if (v.is_number_unsigned()) {
            const auto u = v.get<std::uint64_t>();
            if (std::in_range<T>(u)) return static_cast<T>(u);
        } else if (v.is_number_integer()) {
            const auto i = v.get<std::int64_t>();
            if (std::in_range<T>(i)) return static_cast<T>(i);
        } else if (v.is_number_float()) {
            const double d = v.get<double>();
            if (d == std::trunc(d) && std::abs(d) <= 9007199254740992.0 &&
                std::in_range<T>(static_cast<std::int64_t>(d))) {
                return static_cast<T>(d);
            }
        }
    } else if constexpr (std::is_floating_point_v<T>) {
        if (v.is_number()) return v.get<T>();
    } else if constexpr (std::is_same_v<T, std::string>) {
        if (v.is_string()) return v.get<std::string>();
    } else if constexpr (std::is_same_v<T, std::map<std::string, std::string>>) {
        if (!v.is_object()) return std::nullopt;
        T out;
        for (const auto& item : v.items()) {
            if (!item.value().is_string()) return std::nullopt;
            out.emplace(item.key(), item.value().template get<std::string>());
        }
        return out;
    } else {
        static_assert(detail::is_vector<T>::value, "unsupported type");
        if (!v.is_array()) return std::nullopt;
        T out;
        out.reserve(v.size());
        for (const auto& item : v) {
            auto e = json_convert<typename T::value_type>(item);
            if (!e) return std::nullopt;
            out.push_back(std::move(*e));
        }
        return out;
    }
    return std::nullopt;
}

template <typename T>
[[nodiscard]] T json_field(const nlohmann::json& obj, const char* key, T fallback) {
    if (!obj.is_object()) throw std::invalid_argument("expected an object containing '" + std::string(key) + "'");
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return fallback;
    auto v = json_convert<T>(*it);
    if (!v) throw std::invalid_argument("field '" + std::string(key) + "' has an invalid value");
    return std::move(*v);
}

template <typename T>
[[nodiscard]] T json_field_or(const nlohmann::json& obj, const char* key, T fallback) {
    if (!obj.is_object()) return fallback;
    const auto it = obj.find(key);
    if (it == obj.end()) return fallback;
    auto v = json_convert<T>(*it);
    return v ? std::move(*v) : fallback;
}

}  // namespace st::model
