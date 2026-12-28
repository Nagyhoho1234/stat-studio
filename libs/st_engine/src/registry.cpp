#include "st/engine/registry.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>

namespace st::engine {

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
    if (!options.is_object()) return fallback;
    if (options.contains(key)) {
        const auto& v = options[key];
        if (v.is_number()) return v.get<double>();
        if (v.is_string()) {
            try { return std::stod(v.get<std::string>()); } catch (...) {}
        }
    }
    return fallback;
}

int ProcedureRequest::option_int(const std::string& key, int fallback) const {
    if (!options.is_object()) return fallback;
    if (options.contains(key)) {
        const auto& v = options[key];
        if (v.is_number_integer()) return v.get<int>();
        if (v.is_number()) return static_cast<int>(v.get<double>());
        if (v.is_string()) {
            try { return std::stoi(v.get<std::string>()); } catch (...) {}
        }
    }
    return fallback;
}

bool ProcedureRequest::option_bool(const std::string& key, bool fallback) const {
    if (!options.is_object()) return fallback;
    if (options.contains(key)) {
        const auto& v = options[key];
        if (v.is_boolean()) return v.get<bool>();
        if (v.is_number_integer()) return v.get<int>() != 0;
        if (v.is_string()) {
            const std::string s = v.get<std::string>();
            if (s == "true" || s == "1" || s == "yes" || s == "on") return true;
            if (s == "false" || s == "0" || s == "no" || s == "off") return false;
        }
    }
    return fallback;
}

std::string ProcedureRequest::option_str(const std::string& key,
                                         const std::string& fallback) const {
    if (!options.is_object()) return fallback;
    if (options.contains(key) && options[key].is_string()) {
        return options[key].get<std::string>();
    }
    return fallback;
}

bool ProcedureRequest::output_enabled(const std::string& key, bool default_val) const {
    if (enabled_outputs.empty()) return default_val;
    return std::find(enabled_outputs.begin(), enabled_outputs.end(), key) != enabled_outputs.end();
}

bool ProcedureRequest::is_row_excluded(size_t row) const {
    return std::find(excluded_rows.begin(), excluded_rows.end(), row) != excluded_rows.end();
}

// ---- split_column_list ------------------------------------------------------

std::vector<std::string> split_column_list(std::string_view raw) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&]() {
        auto start = cur.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) {
            cur.clear();
            return;
        }
        auto end = cur.find_last_not_of(" \t\r\n");
        out.push_back(cur.substr(start, end - start + 1));
        cur.clear();
    };
    for (char ch : raw) {
        if (ch == ',' || ch == ';' || ch == '\n') flush();
        else cur.push_back(ch);
    }
    flush();
    return out;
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
    const bool is_new = (procedures_.find(key) == procedures_.end());
    procedures_[key] = proc;
    if (is_new) order_.push_back(key);
    for (const auto& alias : meta.aliases) {
        const std::string akey = normalize_key(alias);
        if (!akey.empty() && akey != key) aliases_[akey] = key;
    }
    return true;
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
    const std::string q = normalize_key(query);
    if (q.empty()) return list_all();
    std::vector<ProcedureMetadata> out;
    for (const auto& k : order_) {
        auto meta = procedures_.at(k)->metadata();
        const bool match =
            normalize_key(meta.id).find(q) != std::string::npos ||
            normalize_key(meta.display_name).find(q) != std::string::npos ||
            normalize_key(meta.menu_path).find(q) != std::string::npos ||
            normalize_key(meta.summary).find(q) != std::string::npos;
        if (match) {
            out.push_back(std::move(meta));
            continue;
        }
        for (const auto& tag : meta.tags) {
            if (normalize_key(tag).find(q) != std::string::npos) {
                out.push_back(std::move(meta));
                break;
            }
        }
    }
    return out;
}

void ProcedureRegistry::clear() noexcept {
    procedures_.clear();
    aliases_.clear();
    order_.clear();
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
    auto res = proc->run(session.databook, request, job);
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (record_run) {
        session.append_run(proc->metadata().id, res.has_value(),
                           res.has_value() ? "OK" : res.error().message, elapsed_ms);
    }
    return res;
}

}  // namespace st::engine
