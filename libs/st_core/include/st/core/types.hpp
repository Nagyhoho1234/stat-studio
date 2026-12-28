#pragma once
// =============================================================================
//  st/core/types.hpp — fundamental constants, Error, Result and Expected
//  Contract-compatible with Geostatistics Workbench gs_core/types.hpp.
// =============================================================================

#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace st::core {

// Surfer/Geostat-Workbench compatible missing value sentinel.
inline constexpr double kNoDataValue = 1.70141e+038;

[[nodiscard]] inline bool is_nodata(double v) noexcept {
    return v == kNoDataValue || std::isnan(v);
}

[[nodiscard]] inline bool is_finite_data(double v) noexcept {
    return !is_nodata(v) && std::isfinite(v);
}

enum class ErrorCode : uint32_t {
    Ok = 0,
    Cancelled,
    InvalidArgument,
    OutOfMemory,
    FileNotFound,
    UnsupportedFormat,
    ParseError,
    CrsMismatch,
    SingularMatrix,
    ConvergenceFailed,
    InsufficientData,
    NotImplemented,
    IoError,
    ScriptError,
    UnknownProcedure
};

[[nodiscard]] constexpr std::string_view error_code_name(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::Ok:                return "Ok";
        case ErrorCode::Cancelled:         return "Cancelled";
        case ErrorCode::InvalidArgument:   return "InvalidArgument";
        case ErrorCode::OutOfMemory:       return "OutOfMemory";
        case ErrorCode::FileNotFound:      return "FileNotFound";
        case ErrorCode::UnsupportedFormat: return "UnsupportedFormat";
        case ErrorCode::ParseError:        return "ParseError";
        case ErrorCode::CrsMismatch:       return "CrsMismatch";
        case ErrorCode::SingularMatrix:    return "SingularMatrix";
        case ErrorCode::ConvergenceFailed: return "ConvergenceFailed";
        case ErrorCode::InsufficientData:  return "InsufficientData";
        case ErrorCode::NotImplemented:    return "NotImplemented";
        case ErrorCode::IoError:           return "IoError";
        case ErrorCode::ScriptError:       return "ScriptError";
        case ErrorCode::UnknownProcedure:  return "UnknownProcedure";
    }
    return "Unknown";
}

struct Error {
    ErrorCode code{ErrorCode::Ok};
    std::string message;
    std::string detail;

    [[nodiscard]] bool ok() const noexcept { return code == ErrorCode::Ok; }
};

[[nodiscard]] inline Error make_error(ErrorCode code, std::string message, std::string detail = {}) {
    return Error{code, std::move(message), std::move(detail)};
}

template <typename E>
struct Unexpected {
    E value;
};

template <typename E>
[[nodiscard]] inline Unexpected<std::decay_t<E>> unexpected(E&& e) {
    return Unexpected<std::decay_t<E>>{std::forward<E>(e)};
}

template <typename T, typename E>
class Expected {
public:
    using value_type = T;
    using error_type = E;

    Expected() requires std::default_initializable<T> : storage_(std::in_place_index<0>) {}
    Expected(const T& v) : storage_(std::in_place_index<0>, v) {}
    Expected(T&& v) noexcept(std::is_nothrow_move_constructible_v<T>)
        : storage_(std::in_place_index<0>, std::move(v)) {}

    Expected(const Unexpected<E>& u) : storage_(std::in_place_index<1>, u.value) {}
    Expected(Unexpected<E>&& u) : storage_(std::in_place_index<1>, std::move(u.value)) {}
    Expected(const E& e) : storage_(std::in_place_index<1>, e) {}
    Expected(E&& e) : storage_(std::in_place_index<1>, std::move(e)) {}

    Expected(const Expected&) = default;
    Expected(Expected&&) noexcept = default;
    Expected& operator=(const Expected&) = default;
    Expected& operator=(Expected&&) noexcept = default;
    ~Expected() = default;

    [[nodiscard]] bool has_value() const noexcept { return storage_.index() == 0; }
    explicit operator bool() const noexcept { return has_value(); }

    [[nodiscard]] T& value() & { return std::get<0>(storage_); }
    [[nodiscard]] const T& value() const& { return std::get<0>(storage_); }
    [[nodiscard]] T&& value() && { return std::get<0>(std::move(storage_)); }

    [[nodiscard]] T& operator*() & noexcept { return std::get<0>(storage_); }
    [[nodiscard]] const T& operator*() const& noexcept { return std::get<0>(storage_); }
    [[nodiscard]] T&& operator*() && noexcept { return std::get<0>(std::move(storage_)); }
    [[nodiscard]] T* operator->() noexcept { return &std::get<0>(storage_); }
    [[nodiscard]] const T* operator->() const noexcept { return &std::get<0>(storage_); }

    [[nodiscard]] E& error() & { return std::get<1>(storage_); }
    [[nodiscard]] const E& error() const& { return std::get<1>(storage_); }
    [[nodiscard]] E&& error() && { return std::get<1>(std::move(storage_)); }

    template <typename U>
    [[nodiscard]] T value_or(U&& fallback) const& {
        return has_value() ? value() : static_cast<T>(std::forward<U>(fallback));
    }

    [[nodiscard]] E error_or(E fallback) const& { return has_value() ? std::move(fallback) : error(); }

private:
    std::variant<T, E> storage_;
};

template <typename E>
class Expected<void, E> {
public:
    using value_type = void;
    using error_type = E;

    Expected() noexcept : storage_(std::in_place_index<0>) {}
    Expected(const Unexpected<E>& u) : storage_(std::in_place_index<1>, u.value) {}
    Expected(Unexpected<E>&& u) : storage_(std::in_place_index<1>, std::move(u.value)) {}
    Expected(const E& e) : storage_(std::in_place_index<1>, e) {}
    Expected(E&& e) : storage_(std::in_place_index<1>, std::move(e)) {}

    Expected(const Expected&) = default;
    Expected(Expected&&) noexcept = default;
    Expected& operator=(const Expected&) = default;
    Expected& operator=(Expected&&) noexcept = default;
    ~Expected() = default;

    [[nodiscard]] bool has_value() const noexcept { return storage_.index() == 0; }
    explicit operator bool() const noexcept { return has_value(); }

    void value() const noexcept {}
    [[nodiscard]] E& error() & { return std::get<1>(storage_); }
    [[nodiscard]] const E& error() const& { return std::get<1>(storage_); }
    [[nodiscard]] E&& error() && { return std::get<1>(std::move(storage_)); }

    [[nodiscard]] E error_or(E fallback) const& { return has_value() ? std::move(fallback) : error(); }

private:
    std::variant<std::monostate, E> storage_;
};

template <typename T>
using Result = Expected<T, Error>;

}  // namespace st::core
