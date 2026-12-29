#include "st/core/number.hpp"
#include "st/engine/registry.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <new>
#include <optional>
#include <set>
#include <sstream>
#include <system_error>

namespace st::engine {

namespace {

std::string_view trim_view(std::string_view s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string_view::npos) return {};
    return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

// Parses the complete string; "9x" is not a number.
std::optional<double> parse_double(std::string_view raw) {
    std::string_view s = trim_view(raw);
    if (s.size() > 1 && s.front() == '+' && s[1] != '-') s.remove_prefix(1);
    double v = 0.0;
    const auto [end, ec] = st::core::from_chars(s.data(), s.data() + s.size(), v);
    if (s.empty() || ec != std::errc{} || end != s.data() + s.size()) return std::nullopt;
    return v;
}

const nlohmann::json* find_option(const nlohmann::json& options, const std::string& key) {
    if (!options.is_object()) return nullptr;
    const auto it = options.find(key);
    return (it != options.end()) ? &*it : nullptr;
}

std::optional<double> json_to_double(const nlohmann::json& v) {
    if (v.is_number()) return v.get<double>();
    if (v.is_string()) return parse_double(v.get_ref<const std::string&>());
    return std::nullopt;
}

std::optional<bool> json_to_bool(const nlohmann::json& v) {
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number()) return v.get<double>() != 0.0;
    if (v.is_string()) {
        const std::string_view s = trim_view(v.get_ref<const std::string&>());
        for (const char* t : {"true", "1", "yes", "on"}) {
            if (st::model::Datasheet::name_eq(s, t)) return true;
        }
        for (const char* f : {"false", "0", "no", "off"}) {
            if (st::model::Datasheet::name_eq(s, f)) return false;
        }
    }
    return std::nullopt;
}

std::optional<std::string> json_to_text(const nlohmann::json& v) {
    if (v.is_string()) return v.get<std::string>();
    if (v.is_boolean()) return std::string(v.get<bool>() ? "true" : "false");
    if (v.is_number_integer()) return v.dump();
    if (v.is_number()) {
        std::array<char, 40> buf{};
        const auto res = std::to_chars(buf.data(), buf.data() + buf.size(), v.get<double>());
        return std::string(buf.data(), res.ptr);
    }
    return std::nullopt;
}

}  // namespace

// ---- ProcedureRequest helpers -----------------------------------------------

std::string ProcedureRequest::input_str(const std::string& key,
                                        const std::string& fallback) const {
    auto it = inputs.find(key);
    if (it != inputs.end() && !it->second.empty()) return it->second;
    // Case-insensitive fallback
    for (const auto& [k, v] : inputs) {
        if (st::model::Datasheet::name_eq(k, key) && !v.empty()) return v;
    }
    return fallback;
}

std::vector<std::string> ProcedureRequest::input_list(const std::string& key) const {
    return split_column_list(input_str(key));
}

double ProcedureRequest::option_double(const std::string& key, double fallback) const {
    const auto* v = find_option(options, key);
    return v ? json_to_double(*v).value_or(fallback) : fallback;
}

int ProcedureRequest::option_int(const std::string& key, int fallback) const {
    const auto* v = find_option(options, key);
    if (!v) return fallback;
    const auto d = json_to_double(*v);
    if (!d || std::isnan(*d)) return fallback;
    constexpr double lo = static_cast<double>(std::numeric_limits<int>::min());
    constexpr double hi = static_cast<double>(std::numeric_limits<int>::max());
    return static_cast<int>(std::clamp(*d, lo, hi));
}

bool ProcedureRequest::option_bool(const std::string& key, bool fallback) const {
    const auto* v = find_option(options, key);
    return v ? json_to_bool(*v).value_or(fallback) : fallback;
}

std::string ProcedureRequest::option_str(const std::string& key,
                                         const std::string& fallback) const {
    const auto* v = find_option(options, key);
    return v ? json_to_text(*v).value_or(fallback) : fallback;
}

bool ProcedureRequest::output_enabled(const std::string& key, bool default_val) const {
    if (enabled_outputs.empty()) return outputs_explicit ? false : default_val;
    return std::find(enabled_outputs.begin(), enabled_outputs.end(), key) != enabled_outputs.end();
}

bool ProcedureRequest::is_row_excluded(size_t row) const {
    return std::binary_search(excluded_rows.begin(), excluded_rows.end(), row);
}

// ---- split_column_list ------------------------------------------------------

namespace {
std::vector<std::string> split_items(std::string_view raw, bool respect_nesting, bool& balanced) {
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    bool quoted = false;
    auto flush = [&]() {
        const std::string_view item = trim_view(cur);
        if (!item.empty()) {
            const bool wrapped = respect_nesting && item.size() >= 2 && item.front() == '"' &&
                                 item.find('"', 1) == item.size() - 1;
            const std::string_view body = wrapped ? item.substr(1, item.size() - 2) : item;
            if (!body.empty()) out.emplace_back(body);
        }
        cur.clear();
    };
    for (char ch : raw) {
        if (respect_nesting) {
            if (ch == '"') quoted = !quoted;
            else if (!quoted && (ch == '(' || ch == '[')) ++depth;
            else if (!quoted && (ch == ')' || ch == ']')) --depth;
            if (depth < 0) break;
        }
        if (!quoted && depth == 0 && (ch == ',' || ch == ';' || ch == '\n')) flush();
        else cur.push_back(ch);
    }
    balanced = (depth == 0 && !quoted);
    flush();
    return out;
}
}  // namespace

std::vector<std::string> split_column_list(std::string_view raw) {
    bool balanced = true;
    auto items = split_items(raw, true, balanced);
    // Unbalanced text cannot be an expression (e.g. a column called "Cu (ppm"): split plainly.
    if (!balanced) items = split_items(raw, false, balanced);
    return items;
}

// ---- ProcedureRegistry ------------------------------------------------------

std::string ProcedureRegistry::normalize_key(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    }
    return out;
}

bool ProcedureRegistry::register_procedure(std::shared_ptr<IProcedure> proc) {
    if (!proc) return false;
    auto meta = proc->metadata();
    const std::string key = normalize_key(meta.id);
    if (key.empty()) return false;
    const bool is_new = procedures_.insert_or_assign(key, proc).second;
    if (is_new) order_.push_back(key);
    for (const auto& alias : meta.aliases) {
        const std::string akey = normalize_key(alias);
        if (!akey.empty() && akey != key) aliases_.emplace(akey, key);
    }
    return is_new;
}

std::shared_ptr<IProcedure> ProcedureRegistry::find(std::string_view id_or_alias) const {
    const std::string key = normalize_key(id_or_alias);
    if (auto it = procedures_.find(key); it != procedures_.end()) return it->second;
    if (auto ait = aliases_.find(key); ait != aliases_.end()) {
        if (auto it = procedures_.find(ait->second); it != procedures_.end()) return it->second;
    }
    return nullptr;
}

bool ProcedureRegistry::contains(std::string_view id_or_alias) const {
    return find(id_or_alias) != nullptr;
}

std::vector<ProcedureMetadata> ProcedureRegistry::list_all() const {
    std::vector<ProcedureMetadata> out;
    out.reserve(order_.size());
    for (const auto& k : order_) {
        out.push_back(procedures_.at(k)->metadata());
    }
    return out;
}

std::vector<ProcedureMetadata> ProcedureRegistry::list_by_category(std::string_view category) const {
    std::vector<ProcedureMetadata> out;
    for (const auto& k : order_) {
        auto meta = procedures_.at(k)->metadata();
        if (st::model::Datasheet::name_eq(meta.category, category)) {
            out.push_back(std::move(meta));
        }
    }
    return out;
}

std::vector<ProcedureMetadata> ProcedureRegistry::search(std::string_view query) const {
    std::vector<std::string> words;
    std::istringstream iss(normalize_key(query));
    for (std::string word; iss >> word;) words.push_back(word);
    std::vector<ProcedureMetadata> out;
    for (const auto& k : order_) {
        auto meta = procedures_.at(k)->metadata();
        std::string text = meta.id + '\n' + meta.display_name + '\n' + meta.menu_path + '\n' + meta.summary;
        for (const auto& tag : meta.tags) text += '\n' + tag;
        for (const auto& alias : meta.aliases) text += '\n' + alias;
        text = normalize_key(text);
        const bool match = std::all_of(words.begin(), words.end(), [&](const std::string& word) {
            return text.find(word) != std::string::npos;
        });
        if (match) out.push_back(std::move(meta));
    }
    return out;
}

void ProcedureRegistry::clear() noexcept {
    procedures_.clear();
    aliases_.clear();
    order_.clear();
}

// ---- execute_procedure ------------------------------------------------------

namespace {

using st::core::Error;
using st::core::ErrorCode;
using st::core::make_error;

bool is_column_list(InputKind k) {
    return k == InputKind::NumericColumnList || k == InputKind::AnyColumnList;
}

bool is_column_kind(InputKind k) {
    return is_column_list(k) || k == InputKind::NumericColumn || k == InputKind::CategoricalColumn ||
           k == InputKind::AnyColumn || k == InputKind::DateTimeColumn;
}

std::optional<Error> validate_inputs(const IProcedure& proc,
                                     const st::model::DataBook& book,
                                     const ProcedureRequest& req) {
    const auto known = [&book](const std::string& token) {
        if (book.resolve_column(token)) return true;
        const auto number = parse_double(token);
        return number && std::isfinite(*number);
    };
    for (const auto& spec : proc.inputs()) {
        if (!is_column_kind(spec.kind)) continue;
        const std::string value = req.input_str(spec.key);
        // The whole text first: a column name may itself contain a comma.
        if (trim_view(value).empty() || known(value)) continue;
        for (const auto& token : split_column_list(value)) {
            if (!known(token)) {
                return make_error(ErrorCode::InvalidArgument,
                                  "Input '" + spec.key + "': column not found: " + token);
            }
        }
    }
    return std::nullopt;
}

std::string option_label(const OptionSpec& spec) { return "Option '" + spec.key + "'"; }

// Converts a supplied value to the declared kind, or explains why it is not acceptable.
std::optional<Error> normalize_option(const OptionSpec& spec, nlohmann::json& value) {
    const auto text = json_to_text(value).value_or(value.dump());
    const auto reject = [&](const std::string& expected) {
        return make_error(ErrorCode::InvalidArgument,
                          option_label(spec) + ": expected " + expected + ", got '" + text + "'");
    };
    switch (spec.kind) {
        case OptionKind::String:
            return std::nullopt;
        case OptionKind::Bool: {
            const auto b = json_to_bool(value);
            if (!b) return reject("true or false");
            value = *b;
            return std::nullopt;
        }
        case OptionKind::Enum: {
            for (const auto& choice : spec.enum_choices) {
                if (st::model::Datasheet::name_eq(trim_view(text), choice)) {
                    value = choice;
                    return std::nullopt;
                }
            }
            if (spec.enum_choices.empty() || value == spec.default_value) return std::nullopt;
            std::string list;
            for (const auto& choice : spec.enum_choices) list += (list.empty() ? "" : ", ") + choice;
            return reject("one of " + list);
        }
        case OptionKind::Int:
        case OptionKind::Double: {
            const bool integral = spec.kind == OptionKind::Int;
            const auto d = json_to_double(value);
            if (!d || !std::isfinite(*d)) return reject(integral ? "an integer" : "a finite number");
            if (integral && (*d != std::trunc(*d) || std::abs(*d) > std::numeric_limits<int>::max())) {
                return reject("an integer");
            }
            // The declared default is always acceptable (it may encode "automatic").
            const bool is_default = json_to_double(spec.default_value) == d;
            if (spec.has_bounds && !is_default && (*d < spec.min_val || *d > spec.max_val)) {
                return reject("a value from " + *json_to_text(spec.min_val) + " to " +
                              *json_to_text(spec.max_val));
            }
            if (integral) value = static_cast<int64_t>(*d);
            else value = *d;
            return std::nullopt;
        }
    }
    return std::nullopt;
}

bool is_unset(const OptionSpec& spec, const nlohmann::json& v) {
    if (v.is_null()) return true;
    return spec.kind != OptionKind::String && v.is_string() &&
           trim_view(v.get_ref<const std::string&>()).empty();
}

std::optional<Error> prepare_options(const IProcedure& proc,
                                     ProcedureRequest& req,
                                     std::vector<std::string>& warnings) {
    if (req.options.is_null()) req.options = nlohmann::json::object();
    if (!req.options.is_object()) {
        return make_error(ErrorCode::InvalidArgument, "Options must be a JSON object");
    }
    const auto specs = proc.options();
    std::set<std::string> known;
    for (const auto& spec : specs) known.insert(spec.key);
    for (const auto& pane : proc.outputs()) {
        for (const auto& spec : pane.pane_options) known.insert(spec.key);
    }

    // Canonical key spelling, then undeclared keys.
    std::vector<std::string> supplied;
    for (const auto& item : req.options.items()) supplied.push_back(item.key());
    for (const auto& key : supplied) {
        if (known.contains(key)) continue;
        const auto match = std::find_if(known.begin(), known.end(), [&](const std::string& k) {
            return st::model::Datasheet::name_eq(k, key);
        });
        if (match != known.end() && !req.options.contains(*match)) {
            req.options[*match] = req.options[key];
            req.options.erase(key);
        } else {
            warnings.push_back("Option '" + key + "' is not declared by this procedure and may be ignored.");
        }
    }

    for (const auto& spec : specs) {
        const auto it = req.options.find(spec.key);
        if (it != req.options.end() && is_unset(spec, *it)) req.options.erase(it);
        if (!req.options.contains(spec.key)) {
            if (spec.required) {
                return make_error(ErrorCode::InvalidArgument, option_label(spec) + " (" + spec.label +
                                                                  ") is required");
            }
            if (!spec.default_value.is_null()) req.options[spec.key] = spec.default_value;
            continue;
        }
        auto& value = req.options[spec.key];
        if (spec.required && value.is_string() && trim_view(value.get_ref<const std::string&>()).empty()) {
            return make_error(ErrorCode::InvalidArgument,
                              option_label(spec) + " (" + spec.label + ") is required");
        }
        if (auto err = normalize_option(spec, value)) return err;
    }
    return std::nullopt;
}

}  // namespace

st::core::Result<ProcedureOutput> execute_procedure(
    const IProcedure& procedure,
    const st::model::DataBook& databook,
    const ProcedureRequest& request,
    st::core::JobContext& job) {
    try {
        job.throw_if_cancelled();
        ProcedureRequest req = request;
        std::sort(req.excluded_rows.begin(), req.excluded_rows.end());
        req.excluded_rows.erase(std::unique(req.excluded_rows.begin(), req.excluded_rows.end()),
                                req.excluded_rows.end());
        std::vector<std::string> warnings;
        if (auto err = validate_inputs(procedure, databook, req)) return *err;
        if (auto err = prepare_options(procedure, req, warnings)) return *err;

        auto res = procedure.run(databook, req, job);
        // Output produced after a cancel request may be partial.
        job.throw_if_cancelled();
        if (res) res->warnings.insert(res->warnings.begin(), warnings.begin(), warnings.end());
        return res;
    } catch (const st::core::CancelledError&) {
        return make_error(ErrorCode::Cancelled, "Cancelled");
    } catch (const std::bad_alloc&) {
        return make_error(ErrorCode::OutOfMemory, "Not enough memory to complete this analysis");
    } catch (const std::exception& e) {
        return make_error(ErrorCode::InvalidArgument, std::string("The analysis failed: ") + e.what());
    } catch (...) {
        return make_error(ErrorCode::InvalidArgument, "The analysis failed: unknown exception");
    }
}

// ---- AnalysisRunner ---------------------------------------------------------

st::core::Result<ProcedureOutput> AnalysisRunner::run(
    st::model::Session& session,
    std::string_view procedure_id,
    const ProcedureRequest& request,
    st::core::JobContext& job,
    bool record_run) const {
    auto proc = registry_.find(procedure_id);
    if (!proc) {
        if (record_run) {
            session.append_run(std::string(procedure_id), false, "Unknown procedure", 0.0);
        }
        return st::core::make_error(st::core::ErrorCode::UnknownProcedure,
                                    "Unknown procedure: " + std::string(procedure_id));
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto res = execute_procedure(*proc, session.databook, request, job);
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (record_run) {
        session.append_run(proc->metadata().id, res.has_value(),
                           res.has_value() ? "OK" : res.error().message, elapsed_ms);
    }
    return res;
}

}  // namespace st::engine
