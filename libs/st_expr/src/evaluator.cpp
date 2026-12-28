#include "st/expr/evaluator.hpp"

#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace st::expr {

namespace {

constexpr int kMaxRecursionDepth = 256;
constexpr std::size_t kMaxGeneratedRows = 1'000'000;

[[nodiscard]] constexpr double qnan() noexcept {
    return std::numeric_limits<double>::quiet_NaN();
}

[[nodiscard]] bool is_missing(double v) noexcept {
    return st::core::is_nodata(v);
}

[[nodiscard]] double normalize_num(double v) noexcept {
    return st::core::is_nodata(v) ? qnan() : v;
}

[[nodiscard]] double sanitize_finite(double v) noexcept {
    return (st::core::is_nodata(v) || !std::isfinite(v)) ? qnan() : v;
}

[[nodiscard]] std::string to_upper_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] bool is_ident_start(char ch) noexcept {
    const auto u = static_cast<unsigned char>(ch);
    return std::isalpha(u) != 0 || ch == '_';
}

[[nodiscard]] bool is_ident_part(char ch) noexcept {
    const auto u = static_cast<unsigned char>(ch);
    return std::isalnum(u) != 0 || ch == '_';
}

[[nodiscard]] st::core::Error parse_err(std::string msg) {
    return st::core::make_error(st::core::ErrorCode::ParseError, std::move(msg));
}

[[nodiscard]] st::core::Error arg_err(std::string msg) {
    return st::core::make_error(st::core::ErrorCode::InvalidArgument, std::move(msg));
}

// =============================================================================
//  Runtime Value (scalar or vector, numeric or text)
// =============================================================================

struct Value {
    enum class Kind : uint8_t { Numeric, Text };

    Kind kind{Kind::Numeric};
    bool is_scalar{true};
    std::vector<double> num;
    std::vector<std::string> text;

    [[nodiscard]] std::size_t size() const noexcept {
        return kind == Kind::Numeric ? num.size() : text.size();
    }

    static Value make_scalar_num(double v) {
        Value out;
        out.kind = Kind::Numeric;
        out.is_scalar = true;
        out.num = {normalize_num(v)};
        return out;
    }

    static Value make_vec_num(std::vector<double> vals) {
        Value out;
        out.kind = Kind::Numeric;
        out.is_scalar = false;
        for (double& v : vals) {
            if (v == st::core::kNoDataValue) v = qnan();
        }
        out.num = std::move(vals);
        return out;
    }

    static Value make_scalar_text(std::string s) {
        Value out;
        out.kind = Kind::Text;
        out.is_scalar = true;
        out.text = {std::move(s)};
        return out;
    }

    static Value make_vec_text(std::vector<std::string> vals) {
        Value out;
        out.kind = Kind::Text;
        out.is_scalar = false;
        out.text = std::move(vals);
        return out;
    }

    [[nodiscard]] double num_at(std::size_t i) const noexcept {
        if (num.empty()) return qnan();
        return is_scalar ? num[0] : num[i];
    }

    [[nodiscard]] const std::string& text_at(std::size_t i) const noexcept {
        return is_scalar ? text[0] : text[i];
    }
};

// Compute broadcast output length and whether result is scalar.
[[nodiscard]] st::core::Result<std::pair<std::size_t, bool>> broadcast_shape(
    const Value& a, const Value& b, std::string_view op_name) {
    if (a.is_scalar && b.is_scalar) {
        return std::pair<std::size_t, bool>{1, true};
    }
    if (a.is_scalar) {
        return std::pair<std::size_t, bool>{b.size(), false};
    }
    if (b.is_scalar) {
        return std::pair<std::size_t, bool>{a.size(), false};
    }
    if (a.size() != b.size()) {
        return arg_err("Vector length mismatch for '" + std::string(op_name) + "': " +
                       std::to_string(a.size()) + " vs " + std::to_string(b.size()));
    }
    return std::pair<std::size_t, bool>{a.size(), false};
}

[[nodiscard]] st::core::Result<std::pair<std::size_t, bool>> broadcast_shape_many(
    const std::vector<Value>& args, std::string_view op_name) {
    bool all_scalar = true;
    std::size_t vec_len = 0;
    for (const auto& a : args) {
        if (!a.is_scalar) {
            if (all_scalar) {
                all_scalar = false;
                vec_len = a.size();
            } else if (a.size() != vec_len) {
                return arg_err("Vector length mismatch in " + std::string(op_name) + ": " +
                               std::to_string(vec_len) + " vs " + std::to_string(a.size()));
            }
        }
    }
    return std::pair<std::size_t, bool>{all_scalar ? 1 : vec_len, all_scalar};
}

[[nodiscard]] st::core::Result<double> require_scalar_num(const Value& v, std::string_view desc) {
    if (v.kind != Value::Kind::Numeric) {
        return arg_err(std::string(desc) + " must be numeric");
    }
    if (!v.is_scalar && v.size() != 1) {
        return arg_err(std::string(desc) + " must be a scalar value");
    }
    if (v.num.empty()) {
        return arg_err(std::string(desc) + " is empty");
    }
    return v.num[0];
}

[[nodiscard]] st::core::Result<std::size_t> require_nonneg_int(const Value& v, std::string_view desc) {
    auto s = require_scalar_num(v, desc);
    if (!s) return s.error();
    if (!st::core::is_finite_data(*s)) {
        return arg_err(std::string(desc) + " must be finite");
    }
    if (*s < 0.0) {
        return arg_err(std::string(desc) + " must be non-negative");
    }
    if (*s > static_cast<double>(kMaxGeneratedRows)) {
        return arg_err(std::string(desc) + " exceeds maximum allowed size");
    }
    return static_cast<std::size_t>(std::llround(*s));
}

template <typename Fn>
[[nodiscard]] st::core::Result<Value> apply_unary_num(const Value& a, std::string_view name, Fn&& fn) {
    if (a.kind != Value::Kind::Numeric) {
        return arg_err("Function " + std::string(name) + " requires a numeric argument");
    }
    if (a.is_scalar) {
        const double x = a.num.empty() ? qnan() : a.num[0];
        return Value::make_scalar_num(is_missing(x) ? qnan() : sanitize_finite(fn(x)));
    }
    std::vector<double> out(a.size(), qnan());
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = a.num[i];
        if (!is_missing(x)) {
            out[i] = sanitize_finite(fn(x));
        }
    }
    return Value::make_vec_num(std::move(out));
}

template <typename Fn>
[[nodiscard]] st::core::Result<Value> apply_binary_num(
    const Value& a, const Value& b, std::string_view name, Fn&& fn) {
    if (a.kind != Value::Kind::Numeric || b.kind != Value::Kind::Numeric) {
        return arg_err("Operator/function '" + std::string(name) + "' requires numeric operands");
    }
    auto shape = broadcast_shape(a, b, name);
    if (!shape) return shape.error();
    const auto [len, is_sc] = *shape;
    if (is_sc) {
        const double av = a.num_at(0);
        const double bv = b.num_at(0);
        const double r = (is_missing(av) || is_missing(bv)) ? qnan() : sanitize_finite(fn(av, bv));
        return Value::make_scalar_num(r);
    }
    std::vector<double> out(len, qnan());
    for (std::size_t i = 0; i < len; ++i) {
        const double av = a.num_at(i);
        const double bv = b.num_at(i);
        if (!is_missing(av) && !is_missing(bv)) {
            out[i] = sanitize_finite(fn(av, bv));
        }
    }
    return Value::make_vec_num(std::move(out));
}

// =============================================================================
//  Lexer
// =============================================================================

enum class TokKind : uint8_t {
    End,
    Number,
    String,
    Ident,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
    Dot,
    Amp,
    Pipe,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge
};

struct Token {
    TokKind kind{TokKind::End};
    std::string text;
    double number{0.0};
    std::size_t pos{0};
};

[[nodiscard]] st::core::Result<std::vector<Token>> tokenize(std::string_view src) {
    std::vector<Token> tokens;
    std::size_t i = 0;
    const std::size_t n = src.size();

    while (i < n) {
        const char ch = src[i];
        const auto uch = static_cast<unsigned char>(ch);
        if (std::isspace(uch) != 0) {
            ++i;
            continue;
        }

        const std::size_t start = i;

        // Number literal (integer, decimal, scientific notation)
        if (std::isdigit(uch) != 0 ||
            (ch == '.' && i + 1 < n && std::isdigit(static_cast<unsigned char>(src[i + 1])) != 0)) {
            while (i < n && std::isdigit(static_cast<unsigned char>(src[i])) != 0) ++i;
            if (i < n && src[i] == '.') {
                ++i;
                while (i < n && std::isdigit(static_cast<unsigned char>(src[i])) != 0) ++i;
            }
            if (i < n && (src[i] == 'e' || src[i] == 'E')) {
                ++i;
                if (i < n && (src[i] == '+' || src[i] == '-')) ++i;
                const std::size_t exp_start = i;
                while (i < n && std::isdigit(static_cast<unsigned char>(src[i])) != 0) ++i;
                if (i == exp_start) {
                    return parse_err("Invalid scientific notation exponent at position " + std::to_string(start));
                }
            }
            const std::string num_str(src.substr(start, i - start));
            char* end_ptr = nullptr;
            const double val = std::strtod(num_str.c_str(), &end_ptr);
            if (end_ptr != num_str.c_str() + num_str.size()) {
                return parse_err("Invalid numeric literal '" + num_str + "' at position " + std::to_string(start));
            }
            tokens.push_back(Token{TokKind::Number, num_str, val, start});
            continue;
        }

        // Double-quoted string literal
        if (ch == '"') {
            ++i;
            std::string str;
            bool closed = false;
            while (i < n) {
                const char sc = src[i++];
                if (sc == '"') {
                    closed = true;
                    break;
                }
                if (sc == '\\' && i < n) {
                    const char esc = src[i++];
                    switch (esc) {
                        case '"':  str.push_back('"'); break;
                        case '\\': str.push_back('\\'); break;
                        case 'n':  str.push_back('\n'); break;
                        case 't':  str.push_back('\t'); break;
                        case 'r':  str.push_back('\r'); break;
                        default:   str.push_back(esc); break;
                    }
                } else {
                    str.push_back(sc);
                }
            }
            if (!closed) {
                return parse_err("Unterminated string literal at position " + std::to_string(start));
            }
            tokens.push_back(Token{TokKind::String, std::move(str), 0.0, start});
            continue;
        }

        // Identifier (or boolean keywords AND / OR)
        if (is_ident_start(ch)) {
            while (i < n && is_ident_part(src[i])) ++i;
            std::string ident(src.substr(start, i - start));
            const std::string up = to_upper_ascii(ident);
            if (up == "AND") {
                tokens.push_back(Token{TokKind::Amp, std::move(ident), 0.0, start});
            } else if (up == "OR") {
                tokens.push_back(Token{TokKind::Pipe, std::move(ident), 0.0, start});
            } else {
                tokens.push_back(Token{TokKind::Ident, std::move(ident), 0.0, start});
            }
            continue;
        }

        // Operators and punctuation
        switch (ch) {
            case '+': tokens.push_back(Token{TokKind::Plus, "+", 0.0, start}); ++i; break;
            case '-': tokens.push_back(Token{TokKind::Minus, "-", 0.0, start}); ++i; break;
            case '*': tokens.push_back(Token{TokKind::Star, "*", 0.0, start}); ++i; break;
            case '/': tokens.push_back(Token{TokKind::Slash, "/", 0.0, start}); ++i; break;
            case '^': tokens.push_back(Token{TokKind::Caret, "^", 0.0, start}); ++i; break;
            case '(': tokens.push_back(Token{TokKind::LParen, "(", 0.0, start}); ++i; break;
            case ')': tokens.push_back(Token{TokKind::RParen, ")", 0.0, start}); ++i; break;
            case ',': tokens.push_back(Token{TokKind::Comma, ",", 0.0, start}); ++i; break;
            case '.': tokens.push_back(Token{TokKind::Dot, ".", 0.0, start}); ++i; break;
            case '&': tokens.push_back(Token{TokKind::Amp, "&", 0.0, start}); ++i; break;
            case '|': tokens.push_back(Token{TokKind::Pipe, "|", 0.0, start}); ++i; break;
            case '=': tokens.push_back(Token{TokKind::Eq, "=", 0.0, start}); ++i; break;
            case '<':
                if (i + 1 < n && src[i + 1] == '>') {
                    tokens.push_back(Token{TokKind::Neq, "<>", 0.0, start});
                    i += 2;
                } else if (i + 1 < n && src[i + 1] == '=') {
                    tokens.push_back(Token{TokKind::Le, "<=", 0.0, start});
                    i += 2;
                } else {
                    tokens.push_back(Token{TokKind::Lt, "<", 0.0, start});
                    ++i;
                }
                break;
            case '>':
                if (i + 1 < n && src[i + 1] == '=') {
                    tokens.push_back(Token{TokKind::Ge, ">=", 0.0, start});
                    i += 2;
                } else {
                    tokens.push_back(Token{TokKind::Gt, ">", 0.0, start});
                    ++i;
                }
                break;
            default:
                return parse_err(std::string("Unexpected character '") + ch +
                                 "' at position " + std::to_string(start));
        }
    }

    tokens.push_back(Token{TokKind::End, {}, 0.0, n});
    return tokens;
}

// =============================================================================
//  AST
// =============================================================================

struct ExprNode;
using ExprPtr = std::unique_ptr<ExprNode>;

struct ExprNode {
    enum class Kind : uint8_t { Number, String, Column, Unary, Binary, Call };
    Kind kind{Kind::Number};
    double number{0.0};
    std::string text;      // string literal, column name, or function name
    TokKind op{TokKind::End};
    std::vector<ExprPtr> args;
};

// =============================================================================
//  Recursive Descent Parser
// =============================================================================

class Parser {
public:
    explicit Parser(const std::vector<Token>& tokens) : tokens_(tokens) {}

    [[nodiscard]] st::core::Result<ExprPtr> parse() {
        if (peek().kind == TokKind::End) {
            return parse_err("Empty expression");
        }
        auto node = parse_or();
        if (!node) return node.error();
        if (peek().kind != TokKind::End) {
            return parse_err("Unexpected token '" + peek().text + "' at position " +
                             std::to_string(peek().pos));
        }
        return node;
    }

private:
    const std::vector<Token>& tokens_;
    std::size_t pos_{0};
    int depth_{0};

    [[nodiscard]] const Token& peek() const noexcept {
        return tokens_[std::min(pos_, tokens_.size() - 1)];
    }

    [[nodiscard]] const Token& advance() noexcept {
        const Token& tok = peek();
        if (pos_ + 1 < tokens_.size()) ++pos_;
        return tok;
    }

    [[nodiscard]] bool match(TokKind kind) noexcept {
        if (peek().kind == kind) {
            (void)advance();
            return true;
        }
        return false;
    }

    struct DepthGuard {
        int& depth;
        bool ok;
        explicit DepthGuard(int& d) : depth(d), ok(d < kMaxRecursionDepth) { ++depth; }
        ~DepthGuard() { --depth; }
    };

    [[nodiscard]] st::core::Result<ExprPtr> parse_or() {
        DepthGuard guard(depth_);
        if (!guard.ok) return parse_err("Expression nesting too deep");

        auto left = parse_and();
        if (!left) return left.error();
        while (match(TokKind::Pipe)) {
            auto right = parse_and();
            if (!right) return right.error();
            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::Binary;
            node->op = TokKind::Pipe;
            node->args.push_back(std::move(*left));
            node->args.push_back(std::move(*right));
            left = std::move(node);
        }
        return left;
    }

    [[nodiscard]] st::core::Result<ExprPtr> parse_and() {
        auto left = parse_cmp();
        if (!left) return left.error();
        while (match(TokKind::Amp)) {
            auto right = parse_cmp();
            if (!right) return right.error();
            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::Binary;
            node->op = TokKind::Amp;
            node->args.push_back(std::move(*left));
            node->args.push_back(std::move(*right));
            left = std::move(node);
        }
        return left;
    }

    [[nodiscard]] static bool is_cmp_op(TokKind k) noexcept {
        return k == TokKind::Eq || k == TokKind::Neq || k == TokKind::Lt ||
               k == TokKind::Le || k == TokKind::Gt || k == TokKind::Ge;
    }

    [[nodiscard]] st::core::Result<ExprPtr> parse_cmp() {
        auto left = parse_add();
        if (!left) return left.error();
        while (is_cmp_op(peek().kind)) {
            const TokKind op = advance().kind;
            auto right = parse_add();
            if (!right) return right.error();
            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::Binary;
            node->op = op;
            node->args.push_back(std::move(*left));
            node->args.push_back(std::move(*right));
            left = std::move(node);
        }
        return left;
    }

    [[nodiscard]] st::core::Result<ExprPtr> parse_add() {
        auto left = parse_mul();
        if (!left) return left.error();
        while (peek().kind == TokKind::Plus || peek().kind == TokKind::Minus) {
            const TokKind op = advance().kind;
            auto right = parse_mul();
            if (!right) return right.error();
            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::Binary;
            node->op = op;
            node->args.push_back(std::move(*left));
            node->args.push_back(std::move(*right));
            left = std::move(node);
        }
        return left;
    }

    [[nodiscard]] st::core::Result<ExprPtr> parse_mul() {
        auto left = parse_unary();
        if (!left) return left.error();
        while (peek().kind == TokKind::Star || peek().kind == TokKind::Slash) {
            const TokKind op = advance().kind;
            auto right = parse_unary();
            if (!right) return right.error();
            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::Binary;
            node->op = op;
            node->args.push_back(std::move(*left));
            node->args.push_back(std::move(*right));
            left = std::move(node);
        }
        return left;
    }

    [[nodiscard]] st::core::Result<ExprPtr> parse_unary() {
        DepthGuard guard(depth_);
        if (!guard.ok) return parse_err("Expression nesting too deep");

        if (peek().kind == TokKind::Plus || peek().kind == TokKind::Minus) {
            const TokKind op = advance().kind;
            auto operand = parse_unary();
            if (!operand) return operand.error();
            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::Unary;
            node->op = op;
            node->args.push_back(std::move(*operand));
            return node;
        }
        return parse_pow();
    }

    [[nodiscard]] st::core::Result<ExprPtr> parse_pow() {
        auto left = parse_primary();
        if (!left) return left.error();
        if (match(TokKind::Caret)) {
            // Right-associative; allows 2^-3 and 2^3^2 while -2^2 is -(2^2).
            auto right = parse_unary();
            if (!right) return right.error();
            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::Binary;
            node->op = TokKind::Caret;
            node->args.push_back(std::move(*left));
            node->args.push_back(std::move(*right));
            return node;
        }
        return left;
    }

    [[nodiscard]] st::core::Result<ExprPtr> parse_primary() {
        DepthGuard guard(depth_);
        if (!guard.ok) return parse_err("Expression nesting too deep");

        const Token& tok = peek();
        if (tok.kind == TokKind::Number) {
            (void)advance();
            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::Number;
            node->number = tok.number;
            return node;
        }

        if (tok.kind == TokKind::String) {
            (void)advance();
            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::String;
            node->text = tok.text;
            return node;
        }

        if (match(TokKind::LParen)) {
            auto inner = parse_or();
            if (!inner) return inner.error();
            if (!match(TokKind::RParen)) {
                return parse_err("Expected ')' at position " + std::to_string(peek().pos));
            }
            return inner;
        }

        if (tok.kind == TokKind::Ident) {
            const std::string name = advance().text;

            // Function call: name(arg1, arg2, ...)
            if (match(TokKind::LParen)) {
                auto node = std::make_unique<ExprNode>();
                node->kind = ExprNode::Kind::Call;
                node->text = name;
                if (!match(TokKind::RParen)) {
                    for (;;) {
                        auto arg = parse_or();
                        if (!arg) return arg.error();
                        node->args.push_back(std::move(*arg));
                        if (match(TokKind::Comma)) continue;
                        if (match(TokKind::RParen)) break;
                        return parse_err("Expected ',' or ')' in call to '" + name +
                                         "' at position " + std::to_string(peek().pos));
                    }
                }
                return node;
            }

            // Qualified column name: A.weight
            if (match(TokKind::Dot)) {
                if (peek().kind != TokKind::Ident) {
                    return parse_err("Expected column name after '" + name + ".' at position " +
                                     std::to_string(peek().pos));
                }
                const std::string col_name = advance().text;
                auto node = std::make_unique<ExprNode>();
                node->kind = ExprNode::Kind::Column;
                node->text = name + "." + col_name;
                return node;
            }

            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::Column;
            node->text = name;
            return node;
        }

        if (tok.kind == TokKind::End) {
            return parse_err("Unexpected end of expression");
        }
        return parse_err("Unexpected token '" + tok.text + "' at position " + std::to_string(tok.pos));
    }
};

// =============================================================================
//  Evaluator Helpers
// =============================================================================

struct EvalContext {
    const st::model::DataBook& databook;
    bool select_mode{false};
    std::size_t select_row_count{0};
};

[[nodiscard]] st::core::Result<Value> eval_node(const ExprNode& node, const EvalContext& ctx);

[[nodiscard]] Value column_to_value(const st::model::Column& col) {
    if (col.type == st::model::ColumnType::Text) {
        return Value::make_vec_text(col.text);
    }
    const std::vector<double>& src =
        (col.type == st::model::ColumnType::DateTime) ? col.datetime : col.numeric;
    std::vector<double> vals(src.size(), qnan());
    for (std::size_t i = 0; i < src.size(); ++i) {
        vals[i] = normalize_num(src[i]);
    }
    return Value::make_vec_num(std::move(vals));
}

[[nodiscard]] double eval_cmp_num(TokKind op, double a, double b) noexcept {
    if (is_missing(a) || is_missing(b)) return qnan();
    bool res = false;
    switch (op) {
        case TokKind::Eq:  res = (a == b); break;
        case TokKind::Neq: res = (a != b); break;
        case TokKind::Lt:  res = (a < b); break;
        case TokKind::Le:  res = (a <= b); break;
        case TokKind::Gt:  res = (a > b); break;
        case TokKind::Ge:  res = (a >= b); break;
        default: return qnan();
    }
    return res ? 1.0 : 0.0;
}

[[nodiscard]] double eval_cmp_text(TokKind op, const std::string& a, const std::string& b) noexcept {
    bool res = false;
    switch (op) {
        case TokKind::Eq:  res = (a == b); break;
        case TokKind::Neq: res = (a != b); break;
        case TokKind::Lt:  res = (a < b); break;
        case TokKind::Le:  res = (a <= b); break;
        case TokKind::Gt:  res = (a > b); break;
        case TokKind::Ge:  res = (a >= b); break;
        default: return qnan();
    }
    return res ? 1.0 : 0.0;
}

// Kleene three-valued logic for boolean & and |
[[nodiscard]] double eval_and(double a, double b) noexcept {
    const bool a_miss = is_missing(a);
    const bool b_miss = is_missing(b);
    const bool a_false = !a_miss && a == 0.0;
    const bool b_false = !b_miss && b == 0.0;
    if (a_false || b_false) return 0.0;
    if (a_miss || b_miss) return qnan();
    return 1.0;
}

[[nodiscard]] double eval_or(double a, double b) noexcept {
    const bool a_miss = is_missing(a);
    const bool b_miss = is_missing(b);
    const bool a_true = !a_miss && a != 0.0;
    const bool b_true = !b_miss && b != 0.0;
    if (a_true || b_true) return 1.0;
    if (a_miss || b_miss) return qnan();
    return 0.0;
}

[[nodiscard]] st::core::Result<void> check_argc(
    std::string_view fn, const std::vector<Value>& args, std::size_t min_c, std::size_t max_c) {
    if (args.size() < min_c || args.size() > max_c) {
        if (min_c == max_c) {
            return arg_err("Function " + std::string(fn) + " expects " +
                           std::to_string(min_c) + " argument(s), got " +
                           std::to_string(args.size()));
        }
        return arg_err("Function " + std::string(fn) + " expects " +
                       std::to_string(min_c) + " to " + std::to_string(max_c) +
                       " argument(s), got " + std::to_string(args.size()));
    }
    return {};
}

[[nodiscard]] std::vector<double> finite_of(const Value& v) {
    std::vector<double> out;
    out.reserve(v.num.size());
    for (double x : v.num) {
        if (st::core::is_finite_data(x)) out.push_back(x);
    }
    return out;
}

[[nodiscard]] st::core::Result<Value> eval_call(
    std::string_view raw_name, const std::vector<ExprPtr>& arg_nodes, const EvalContext& ctx) {
    const std::string fn = to_upper_ascii(raw_name);

    // Evaluate arguments
    std::vector<Value> args;
    args.reserve(arg_nodes.size());
    for (const auto& an : arg_nodes) {
        auto val = eval_node(*an, ctx);
        if (!val) return val.error();
        args.push_back(std::move(*val));
    }

    // ---- Constants ----------------------------------------------------------
    if (fn == "PI") {
        if (auto ok = check_argc(fn, args, 0, 0); !ok) return ok.error();
        return Value::make_scalar_num(std::numbers::pi);
    }

    // ---- Select-only helpers ------------------------------------------------
    if (fn == "FIRST") {
        if (!ctx.select_mode) return arg_err("FIRST(k) is only valid in a select expression");
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        auto k_res = require_nonneg_int(args[0], "FIRST argument k");
        if (!k_res) return k_res.error();
        const std::size_t n = ctx.select_row_count;
        const std::size_t k = std::min(*k_res, n);
        std::vector<double> out(n, 0.0);
        for (std::size_t i = 0; i < k; ++i) out[i] = 1.0;
        return Value::make_vec_num(std::move(out));
    }

    if (fn == "LAST") {
        if (!ctx.select_mode) return arg_err("LAST(k) is only valid in a select expression");
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        auto k_res = require_nonneg_int(args[0], "LAST argument k");
        if (!k_res) return k_res.error();
        const std::size_t n = ctx.select_row_count;
        const std::size_t k = std::min(*k_res, n);
        std::vector<double> out(n, 0.0);
        for (std::size_t i = n - k; i < n; ++i) out[i] = 1.0;
        return Value::make_vec_num(std::move(out));
    }

    if (fn == "RANDOM") {
        if (!ctx.select_mode) return arg_err("RANDOM(k) is only valid in a select expression");
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        auto k_res = require_nonneg_int(args[0], "RANDOM argument k");
        if (!k_res) return k_res.error();
        const std::size_t n = ctx.select_row_count;
        const std::size_t k = std::min(*k_res, n);
        std::vector<std::size_t> idx(n);
        std::iota(idx.begin(), idx.end(), std::size_t{0});
        thread_local std::mt19937_64 rng{std::random_device{}()};
        std::shuffle(idx.begin(), idx.end(), rng);
        std::vector<double> out(n, 0.0);
        for (std::size_t i = 0; i < k; ++i) out[idx[i]] = 1.0;
        return Value::make_vec_num(std::move(out));
    }

    if (fn == "ROWS") {
        if (!ctx.select_mode) return arg_err("ROWS(from, to) is only valid in a select expression");
        if (auto ok = check_argc(fn, args, 2, 2); !ok) return ok.error();
        auto from_res = require_scalar_num(args[0], "ROWS 'from'");
        if (!from_res) return from_res.error();
        auto to_res = require_scalar_num(args[1], "ROWS 'to'");
        if (!to_res) return to_res.error();
        if (!st::core::is_finite_data(*from_res) || !st::core::is_finite_data(*to_res)) {
            return arg_err("ROWS bounds must be finite");
        }
        const auto from_1 = static_cast<std::int64_t>(std::llround(*from_res));
        const auto to_1 = static_cast<std::int64_t>(std::llround(*to_res));
        const std::size_t n = ctx.select_row_count;
        std::vector<double> out(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            const auto row_1 = static_cast<std::int64_t>(i) + 1;
            if (row_1 >= from_1 && row_1 <= to_1) out[i] = 1.0;
        }
        return Value::make_vec_num(std::move(out));
    }

    // ---- Elementary math unary functions ------------------------------------
    if (fn == "ABS") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::abs(x); });
    }
    if (fn == "SQRT") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return x < 0.0 ? qnan() : std::sqrt(x); });
    }
    if (fn == "LOG" || fn == "LN") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return x <= 0.0 ? qnan() : std::log(x); });
    }
    if (fn == "LOG10") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return x <= 0.0 ? qnan() : std::log10(x); });
    }
    if (fn == "EXP") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::exp(x); });
    }
    if (fn == "SIN" || fn == "SINR") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::sin(x); });
    }
    if (fn == "COS" || fn == "COSR") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::cos(x); });
    }
    if (fn == "TAN" || fn == "TANR") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::tan(x); });
    }
    if (fn == "SIND") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::sin(x * std::numbers::pi / 180.0); });
    }
    if (fn == "COSD") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::cos(x * std::numbers::pi / 180.0); });
    }
    if (fn == "TAND") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::tan(x * std::numbers::pi / 180.0); });
    }
    if (fn == "ASIN" || fn == "ASINR") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) {
            return (x < -1.0 || x > 1.0) ? qnan() : std::asin(x);
        });
    }
    if (fn == "ACOS" || fn == "ACOSR") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) {
            return (x < -1.0 || x > 1.0) ? qnan() : std::acos(x);
        });
    }
    if (fn == "ATAN" || fn == "ATANR") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::atan(x); });
    }
    if (fn == "SINH") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::sinh(x); });
    }
    if (fn == "COSH") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::cosh(x); });
    }
    if (fn == "TANH") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::tanh(x); });
    }
    if (fn == "ASINH") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::asinh(x); });
    }
    if (fn == "ACOSH") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return x < 1.0 ? qnan() : std::acosh(x); });
    }
    if (fn == "ATANH") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) {
            return (x <= -1.0 || x >= 1.0) ? qnan() : std::atanh(x);
        });
    }
    if (fn == "FLOOR") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::floor(x); });
    }
    if (fn == "CEIL") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::ceil(x); });
    }
    if (fn == "INT" || fn == "TRUNCATE") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) { return std::trunc(x); });
    }
    if (fn == "SIGN") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        return apply_unary_num(args[0], fn, [](double x) {
            if (x > 0.0) return 1.0;
            if (x < 0.0) return -1.0;
            return 0.0;
        });
    }

    // ---- Rounding, modulo, power --------------------------------------------
    if (fn == "ROUND" || fn == "ROUNDTO") {
        if (auto ok = check_argc(fn, args, 1, 2); !ok) return ok.error();
        if (args.size() == 1) {
            return apply_unary_num(args[0], fn, [](double x) { return std::round(x); });
        }
        return apply_binary_num(args[0], args[1], fn, [](double x, double d) {
            const double scale = std::pow(10.0, d);
            if (!std::isfinite(scale) || scale == 0.0) return qnan();
            return std::round(x * scale) / scale;
        });
    }
    if (fn == "MOD") {
        if (auto ok = check_argc(fn, args, 2, 2); !ok) return ok.error();
        return apply_binary_num(args[0], args[1], fn, [](double x, double y) {
            return y == 0.0 ? qnan() : std::fmod(x, y);
        });
    }
    if (fn == "POW" || fn == "POWER") {
        if (auto ok = check_argc(fn, args, 2, 2); !ok) return ok.error();
        return apply_binary_num(args[0], args[1], fn, [](double x, double y) {
            return std::pow(x, y);
        });
    }

    // ---- Missingness helpers ------------------------------------------------
    if (fn == "ISMISSING" || fn == "ISNOTMISSING") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        const bool invert = (fn == "ISNOTMISSING");
        const auto& a = args[0];
        auto flag = [invert](bool miss) noexcept { return (invert ? !miss : miss) ? 1.0 : 0.0; };
        if (a.is_scalar) {
            const bool miss = (a.kind == Value::Kind::Numeric)
                ? (a.num.empty() || is_missing(a.num[0]))
                : (a.text.empty() || a.text[0].empty());
            return Value::make_scalar_num(flag(miss));
        }
        std::vector<double> out(a.size(), 0.0);
        for (std::size_t i = 0; i < a.size(); ++i) {
            const bool miss = (a.kind == Value::Kind::Numeric)
                ? is_missing(a.num[i])
                : a.text[i].empty();
            out[i] = flag(miss);
        }
        return Value::make_vec_num(std::move(out));
    }

    // ---- Summary / Aggregation functions ------------------------------------
    if (fn == "MIN" || fn == "MAX") {
        if (auto ok = check_argc(fn, args, 1, 64); !ok) return ok.error();
        const bool is_min = (fn == "MIN");
        for (const auto& a : args) {
            if (a.kind != Value::Kind::Numeric) {
                return arg_err("Function " + fn + " requires numeric arguments");
            }
        }
        if (args.size() == 1) {
            const auto vals = finite_of(args[0]);
            if (vals.empty()) return Value::make_scalar_num(qnan());
            const auto it = is_min
                ? std::min_element(vals.begin(), vals.end())
                : std::max_element(vals.begin(), vals.end());
            return Value::make_scalar_num(*it);
        }
        auto shape = broadcast_shape_many(args, fn);
        if (!shape) return shape.error();
        const auto [len, is_sc] = *shape;
        auto combine_at = [&](std::size_t i) -> double {
            double acc = args[0].num_at(i);
            if (is_missing(acc)) return qnan();
            for (std::size_t k = 1; k < args.size(); ++k) {
                const double v = args[k].num_at(i);
                if (is_missing(v)) return qnan();
                acc = is_min ? std::min(acc, v) : std::max(acc, v);
            }
            return acc;
        };
        if (is_sc) return Value::make_scalar_num(combine_at(0));
        std::vector<double> out(len, qnan());
        for (std::size_t i = 0; i < len; ++i) out[i] = combine_at(i);
        return Value::make_vec_num(std::move(out));
    }

    if (fn == "SUM") {
        if (auto ok = check_argc(fn, args, 1, 64); !ok) return ok.error();
        double total = 0.0;
        std::size_t count = 0;
        for (const auto& a : args) {
            if (a.kind != Value::Kind::Numeric) {
                return arg_err("Function SUM requires numeric arguments");
            }
            for (double v : a.num) {
                if (st::core::is_finite_data(v)) {
                    total += v;
                    ++count;
                }
            }
        }
        return Value::make_scalar_num(count > 0 ? total : qnan());
    }

    if (fn == "AVG" || fn == "MEAN" || fn == "MEDIAN" || fn == "SD" ||
        fn == "VAR" || fn == "VARIANCE" || fn == "RANGE" || fn == "IQR" ||
        fn == "SERROR" || fn == "SKEWNESS" || fn == "KURTOSIS") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        if (args[0].kind != Value::Kind::Numeric) {
            return arg_err("Function " + fn + " requires a numeric argument");
        }
        const auto s = st::math::compute_summary_stats(args[0].num);
        if (s.count == 0) return Value::make_scalar_num(qnan());
        if (fn == "AVG" || fn == "MEAN") return Value::make_scalar_num(s.mean);
        if (fn == "MEDIAN") return Value::make_scalar_num(s.median);
        if (fn == "RANGE") return Value::make_scalar_num(s.range);
        if (fn == "IQR") return Value::make_scalar_num(s.iqr);
        if (s.count < 2) return Value::make_scalar_num(qnan());
        if (fn == "SD") return Value::make_scalar_num(s.stddev);
        if (fn == "VAR" || fn == "VARIANCE") return Value::make_scalar_num(s.variance);
        if (fn == "SERROR") return Value::make_scalar_num(s.std_error);
        if (fn == "SKEWNESS") return Value::make_scalar_num(s.count >= 3 ? s.skewness : qnan());
        return Value::make_scalar_num(s.count >= 4 ? s.kurtosis : qnan());
    }

    // ---- COUNT(x) or COUNT(from, to[, by]) ----------------------------------
    if (fn == "COUNT") {
        if (auto ok = check_argc(fn, args, 1, 3); !ok) return ok.error();
        if (args.size() == 1) {
            const auto& a = args[0];
            std::size_t cnt = 0;
            if (a.kind == Value::Kind::Numeric) {
                for (double v : a.num) {
                    if (st::core::is_finite_data(v)) ++cnt;
                }
            } else {
                for (const auto& s : a.text) {
                    if (!s.empty()) ++cnt;
                }
            }
            return Value::make_scalar_num(static_cast<double>(cnt));
        }
        auto from_res = require_scalar_num(args[0], "COUNT 'from'");
        if (!from_res) return from_res.error();
        auto to_res = require_scalar_num(args[1], "COUNT 'to'");
        if (!to_res) return to_res.error();
        if (!st::core::is_finite_data(*from_res) || !st::core::is_finite_data(*to_res)) {
            return arg_err("COUNT bounds must be finite");
        }
        double step = (*to_res >= *from_res) ? 1.0 : -1.0;
        if (args.size() == 3) {
            auto step_res = require_scalar_num(args[2], "COUNT 'by'");
            if (!step_res) return step_res.error();
            if (!st::core::is_finite_data(*step_res) || *step_res == 0.0) {
                return arg_err("COUNT step 'by' must be finite and non-zero");
            }
            step = *step_res;
        }
        std::vector<double> seq;
        const double eps = std::abs(step) * 1e-9;
        if (step > 0.0) {
            for (std::size_t k = 0;; ++k) {
                const double val = *from_res + static_cast<double>(k) * step;
                if (val > *to_res + eps) break;
                if (seq.size() >= kMaxGeneratedRows) {
                    return arg_err("COUNT sequence exceeds maximum allowed length");
                }
                seq.push_back(val);
            }
        } else {
            for (std::size_t k = 0;; ++k) {
                const double val = *from_res + static_cast<double>(k) * step;
                if (val < *to_res - eps) break;
                if (seq.size() >= kMaxGeneratedRows) {
                    return arg_err("COUNT sequence exceeds maximum allowed length");
                }
                seq.push_back(val);
            }
        }
        return Value::make_vec_num(std::move(seq));
    }

    // ---- STANDARDIZE, RANK --------------------------------------------------
    if (fn == "STANDARDIZE") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        if (args[0].kind != Value::Kind::Numeric) {
            return arg_err("Function STANDARDIZE requires a numeric argument");
        }
        const auto s = st::math::compute_summary_stats(args[0].num);
        const std::size_t n = args[0].size();
        std::vector<double> out(n, qnan());
        if (s.count >= 2 && s.stddev > 0.0 && std::isfinite(s.stddev)) {
            for (std::size_t i = 0; i < n; ++i) {
                const double x = args[0].num[i];
                if (!is_missing(x)) {
                    out[i] = sanitize_finite((x - s.mean) / s.stddev);
                }
            }
        }
        return args[0].is_scalar ? Value::make_scalar_num(out.empty() ? qnan() : out[0])
                                 : Value::make_vec_num(std::move(out));
    }

    if (fn == "RANK") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        if (args[0].kind != Value::Kind::Numeric) {
            return arg_err("Function RANK requires a numeric argument");
        }
        const std::size_t n = args[0].size();
        std::vector<double> out(n, qnan());
        std::vector<std::size_t> idx;
        idx.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (st::core::is_finite_data(args[0].num[i])) idx.push_back(i);
        }
        std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) {
            return args[0].num[a] < args[0].num[b];
        });
        std::size_t i = 0;
        while (i < idx.size()) {
            std::size_t j = i + 1;
            while (j < idx.size() && args[0].num[idx[j]] == args[0].num[idx[i]]) {
                ++j;
            }
            const double avg_rank = 0.5 * (static_cast<double>(i + 1) + static_cast<double>(j));
            for (std::size_t m = i; m < j; ++m) {
                out[idx[m]] = avg_rank;
            }
            i = j;
        }
        return args[0].is_scalar ? Value::make_scalar_num(out.empty() ? qnan() : out[0])
                                 : Value::make_vec_num(std::move(out));
    }

    // ---- Sequential operators: DIFF, LAG, LEAD, CUMSUM / RUNTOT -------------
    if (fn == "DIFF") {
        if (auto ok = check_argc(fn, args, 1, 2); !ok) return ok.error();
        if (args[0].kind != Value::Kind::Numeric) {
            return arg_err("Function DIFF requires a numeric column");
        }
        std::size_t k = 1;
        if (args.size() == 2) {
            auto k_res = require_nonneg_int(args[1], "DIFF lag k");
            if (!k_res) return k_res.error();
            k = *k_res;
        }
        const std::size_t n = args[0].size();
        std::vector<double> out(n, qnan());
        for (std::size_t i = k; i < n; ++i) {
            const double cur = args[0].num[i];
            const double prev = args[0].num[i - k];
            if (!is_missing(cur) && !is_missing(prev)) {
                out[i] = sanitize_finite(cur - prev);
            }
        }
        return Value::make_vec_num(std::move(out));
    }

    if (fn == "LAG") {
        if (auto ok = check_argc(fn, args, 1, 2); !ok) return ok.error();
        std::size_t k = 1;
        if (args.size() == 2) {
            auto k_res = require_nonneg_int(args[1], "LAG offset k");
            if (!k_res) return k_res.error();
            k = *k_res;
        }
        const std::size_t n = args[0].size();
        if (args[0].kind == Value::Kind::Text) {
            std::vector<std::string> out(n);
            for (std::size_t i = k; i < n; ++i) out[i] = args[0].text[i - k];
            return Value::make_vec_text(std::move(out));
        }
        std::vector<double> out(n, qnan());
        for (std::size_t i = k; i < n; ++i) out[i] = args[0].num[i - k];
        return Value::make_vec_num(std::move(out));
    }

    if (fn == "LEAD") {
        if (auto ok = check_argc(fn, args, 1, 2); !ok) return ok.error();
        std::size_t k = 1;
        if (args.size() == 2) {
            auto k_res = require_nonneg_int(args[1], "LEAD offset k");
            if (!k_res) return k_res.error();
            k = *k_res;
        }
        const std::size_t n = args[0].size();
        if (args[0].kind == Value::Kind::Text) {
            std::vector<std::string> out(n);
            for (std::size_t i = 0; i + k < n; ++i) out[i] = args[0].text[i + k];
            return Value::make_vec_text(std::move(out));
        }
        std::vector<double> out(n, qnan());
        for (std::size_t i = 0; i + k < n; ++i) out[i] = args[0].num[i + k];
        return Value::make_vec_num(std::move(out));
    }

    if (fn == "CUMSUM" || fn == "RUNTOT") {
        if (auto ok = check_argc(fn, args, 1, 1); !ok) return ok.error();
        if (args[0].kind != Value::Kind::Numeric) {
            return arg_err("Function " + fn + " requires a numeric argument");
        }
        const std::size_t n = args[0].size();
        std::vector<double> out(n, qnan());
        double running = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double x = args[0].num[i];
            if (!is_missing(x)) {
                running += x;
                out[i] = sanitize_finite(running);
            }
        }
        return args[0].is_scalar ? Value::make_scalar_num(out.empty() ? qnan() : out[0])
                                 : Value::make_vec_num(std::move(out));
    }

    // ---- Conditional IF(cond, then_val, else_val) ---------------------------
    if (fn == "IF") {
        if (auto ok = check_argc(fn, args, 3, 3); !ok) return ok.error();
        if (args[0].kind != Value::Kind::Numeric) {
            return arg_err("IF condition must be numeric");
        }
        if (args[1].kind != args[2].kind) {
            return arg_err("IF true and false branches must have the same type");
        }
        auto shape = broadcast_shape_many(args, fn);
        if (!shape) return shape.error();
        const auto [len, is_sc] = *shape;
        if (args[1].kind == Value::Kind::Text) {
            if (is_sc) {
                const double c = args[0].num_at(0);
                if (is_missing(c)) return Value::make_scalar_text({});
                return Value::make_scalar_text(c != 0.0 ? args[1].text_at(0) : args[2].text_at(0));
            }
            std::vector<std::string> out(len);
            for (std::size_t i = 0; i < len; ++i) {
                const double c = args[0].num_at(i);
                if (!is_missing(c)) {
                    out[i] = (c != 0.0) ? args[1].text_at(i) : args[2].text_at(i);
                }
            }
            return Value::make_vec_text(std::move(out));
        }
        if (is_sc) {
            const double c = args[0].num_at(0);
            if (is_missing(c)) return Value::make_scalar_num(qnan());
            return Value::make_scalar_num(c != 0.0 ? args[1].num_at(0) : args[2].num_at(0));
        }
        std::vector<double> out(len, qnan());
        for (std::size_t i = 0; i < len; ++i) {
            const double c = args[0].num_at(i);
            if (!is_missing(c)) {
                out[i] = (c != 0.0) ? args[1].num_at(i) : args[2].num_at(i);
            }
        }
        return Value::make_vec_num(std::move(out));
    }

    // ---- Distribution CDF / Quantile functions ------------------------------
    if (fn == "NORMAL") {
        if (args.size() != 1 && args.size() != 3) {
            return arg_err("Function NORMAL expects 1 or 3 arguments: NORMAL(x) or NORMAL(x, mu, sigma)");
        }
        for (const auto& a : args) {
            if (a.kind != Value::Kind::Numeric) return arg_err("Function NORMAL requires numeric arguments");
        }
        auto shape = broadcast_shape_many(args, fn);
        if (!shape) return shape.error();
        const auto [len, is_sc] = *shape;
        auto eval_at = [&](std::size_t i) -> double {
            const double x = args[0].num_at(i);
            const double mu = (args.size() == 3) ? args[1].num_at(i) : 0.0;
            const double sigma = (args.size() == 3) ? args[2].num_at(i) : 1.0;
            if (is_missing(x) || is_missing(mu) || is_missing(sigma) || sigma <= 0.0) return qnan();
            return sanitize_finite(st::math::normal_cdf(x, mu, sigma));
        };
        if (is_sc) return Value::make_scalar_num(eval_at(0));
        std::vector<double> out(len, qnan());
        for (std::size_t i = 0; i < len; ++i) out[i] = eval_at(i);
        return Value::make_vec_num(std::move(out));
    }

    if (fn == "INVNORMAL") {
        if (args.size() != 1 && args.size() != 3) {
            return arg_err("Function INVNORMAL expects 1 or 3 arguments: INVNORMAL(p) or INVNORMAL(p, mu, sigma)");
        }
        for (const auto& a : args) {
            if (a.kind != Value::Kind::Numeric) return arg_err("Function INVNORMAL requires numeric arguments");
        }
        auto shape = broadcast_shape_many(args, fn);
        if (!shape) return shape.error();
        const auto [len, is_sc] = *shape;
        auto eval_at = [&](std::size_t i) -> double {
            const double p = args[0].num_at(i);
            const double mu = (args.size() == 3) ? args[1].num_at(i) : 0.0;
            const double sigma = (args.size() == 3) ? args[2].num_at(i) : 1.0;
            if (is_missing(p) || is_missing(mu) || is_missing(sigma) ||
                sigma <= 0.0 || p <= 0.0 || p >= 1.0) {
                return qnan();
            }
            return sanitize_finite(st::math::normal_quantile(p, mu, sigma));
        };
        if (is_sc) return Value::make_scalar_num(eval_at(0));
        std::vector<double> out(len, qnan());
        for (std::size_t i = 0; i < len; ++i) out[i] = eval_at(i);
        return Value::make_vec_num(std::move(out));
    }

    if (fn == "UNIFORM") {
        if (args.size() != 1 && args.size() != 3) {
            return arg_err("Function UNIFORM expects 1 or 3 arguments: UNIFORM(x) or UNIFORM(x, a, b)");
        }
        for (const auto& a : args) {
            if (a.kind != Value::Kind::Numeric) return arg_err("Function UNIFORM requires numeric arguments");
        }
        auto shape = broadcast_shape_many(args, fn);
        if (!shape) return shape.error();
        const auto [len, is_sc] = *shape;
        auto eval_at = [&](std::size_t i) -> double {
            const double x = args[0].num_at(i);
            const double a = (args.size() == 3) ? args[1].num_at(i) : 0.0;
            const double b = (args.size() == 3) ? args[2].num_at(i) : 1.0;
            if (is_missing(x) || is_missing(a) || is_missing(b) || b <= a) return qnan();
            if (x <= a) return 0.0;
            if (x >= b) return 1.0;
            return sanitize_finite((x - a) / (b - a));
        };
        if (is_sc) return Value::make_scalar_num(eval_at(0));
        std::vector<double> out(len, qnan());
        for (std::size_t i = 0; i < len; ++i) out[i] = eval_at(i);
        return Value::make_vec_num(std::move(out));
    }

    // ---- Random number generators -------------------------------------------
    if (fn == "RNORMAL") {
        if (args.size() != 1 && args.size() != 3) {
            return arg_err("Function RNORMAL expects 1 or 3 arguments: RNORMAL(n[, mu, sigma])");
        }
        auto n_res = require_nonneg_int(args[0], "RNORMAL sample size n");
        if (!n_res) return n_res.error();
        double mu = 0.0;
        double sigma = 1.0;
        if (args.size() == 3) {
            auto mu_res = require_scalar_num(args[1], "RNORMAL mu");
            if (!mu_res) return mu_res.error();
            auto sd_res = require_scalar_num(args[2], "RNORMAL sigma");
            if (!sd_res) return sd_res.error();
            if (!st::core::is_finite_data(*mu_res) || !st::core::is_finite_data(*sd_res) || *sd_res <= 0.0) {
                return arg_err("RNORMAL requires finite mu and sigma > 0");
            }
            mu = *mu_res;
            sigma = *sd_res;
        }
        thread_local std::mt19937_64 rng{std::random_device{}()};
        std::normal_distribution<double> dist(mu, sigma);
        std::vector<double> out(*n_res);
        for (double& v : out) v = dist(rng);
        return Value::make_vec_num(std::move(out));
    }

    if (fn == "RUNIFORM") {
        if (args.size() != 1 && args.size() != 3) {
            return arg_err("Function RUNIFORM expects 1 or 3 arguments: RUNIFORM(n[, min, max])");
        }
        auto n_res = require_nonneg_int(args[0], "RUNIFORM sample size n");
        if (!n_res) return n_res.error();
        double lo = 0.0;
        double hi = 1.0;
        if (args.size() == 3) {
            auto lo_res = require_scalar_num(args[1], "RUNIFORM min");
            if (!lo_res) return lo_res.error();
            auto hi_res = require_scalar_num(args[2], "RUNIFORM max");
            if (!hi_res) return hi_res.error();
            if (!st::core::is_finite_data(*lo_res) || !st::core::is_finite_data(*hi_res) || *hi_res <= *lo_res) {
                return arg_err("RUNIFORM requires finite min < max");
            }
            lo = *lo_res;
            hi = *hi_res;
        }
        thread_local std::mt19937_64 rng{std::random_device{}()};
        std::uniform_real_distribution<double> dist(lo, hi);
        std::vector<double> out(*n_res);
        for (double& v : out) v = dist(rng);
        return Value::make_vec_num(std::move(out));
    }

    return arg_err("Unknown function: " + std::string(raw_name));
}

[[nodiscard]] st::core::Result<Value> eval_node(const ExprNode& node, const EvalContext& ctx) {
    switch (node.kind) {
        case ExprNode::Kind::Number:
            return Value::make_scalar_num(node.number);

        case ExprNode::Kind::String:
            return Value::make_scalar_text(node.text);

        case ExprNode::Kind::Column: {
            if (const auto* col = ctx.databook.resolve_column(node.text)) {
                return column_to_value(*col);
            }
            if (to_upper_ascii(node.text) == "PI") {
                return Value::make_scalar_num(std::numbers::pi);
            }
            return arg_err("Unknown column: '" + node.text + "'");
        }

        case ExprNode::Kind::Unary: {
            auto val = eval_node(*node.args[0], ctx);
            if (!val) return val.error();
            if (node.op == TokKind::Plus) {
                return apply_unary_num(*val, "+", [](double x) { return x; });
            }
            return apply_unary_num(*val, "-", [](double x) { return -x; });
        }

        case ExprNode::Kind::Binary: {
            auto left = eval_node(*node.args[0], ctx);
            if (!left) return left.error();
            auto right = eval_node(*node.args[1], ctx);
            if (!right) return right.error();

            switch (node.op) {
                case TokKind::Plus:
                    return apply_binary_num(*left, *right, "+", [](double a, double b) { return a + b; });
                case TokKind::Minus:
                    return apply_binary_num(*left, *right, "-", [](double a, double b) { return a - b; });
                case TokKind::Star:
                    return apply_binary_num(*left, *right, "*", [](double a, double b) { return a * b; });
                case TokKind::Slash:
                    return apply_binary_num(*left, *right, "/", [](double a, double b) {
                        return b == 0.0 ? qnan() : a / b;
                    });
                case TokKind::Caret:
                    return apply_binary_num(*left, *right, "^", [](double a, double b) {
                        return std::pow(a, b);
                    });
                case TokKind::Amp: {
                    if (left->kind != Value::Kind::Numeric || right->kind != Value::Kind::Numeric) {
                        return arg_err("Operator '&' requires numeric operands");
                    }
                    auto shape = broadcast_shape(*left, *right, "&");
                    if (!shape) return shape.error();
                    const auto [len, is_sc] = *shape;
                    if (is_sc) return Value::make_scalar_num(eval_and(left->num_at(0), right->num_at(0)));
                    std::vector<double> out(len, qnan());
                    for (std::size_t i = 0; i < len; ++i) {
                        out[i] = eval_and(left->num_at(i), right->num_at(i));
                    }
                    return Value::make_vec_num(std::move(out));
                }
                case TokKind::Pipe: {
                    if (left->kind != Value::Kind::Numeric || right->kind != Value::Kind::Numeric) {
                        return arg_err("Operator '|' requires numeric operands");
                    }
                    auto shape = broadcast_shape(*left, *right, "|");
                    if (!shape) return shape.error();
                    const auto [len, is_sc] = *shape;
                    if (is_sc) return Value::make_scalar_num(eval_or(left->num_at(0), right->num_at(0)));
                    std::vector<double> out(len, qnan());
                    for (std::size_t i = 0; i < len; ++i) {
                        out[i] = eval_or(left->num_at(i), right->num_at(i));
                    }
                    return Value::make_vec_num(std::move(out));
                }
                case TokKind::Eq:
                case TokKind::Neq:
                case TokKind::Lt:
                case TokKind::Le:
                case TokKind::Gt:
                case TokKind::Ge: {
                    if (left->kind != right->kind) {
                        return arg_err("Cannot compare numeric and text values");
                    }
                    auto shape = broadcast_shape(*left, *right, "comparison");
                    if (!shape) return shape.error();
                    const auto [len, is_sc] = *shape;
                    if (left->kind == Value::Kind::Text) {
                        if (is_sc) {
                            return Value::make_scalar_num(eval_cmp_text(node.op, left->text_at(0), right->text_at(0)));
                        }
                        std::vector<double> out(len, 0.0);
                        for (std::size_t i = 0; i < len; ++i) {
                            out[i] = eval_cmp_text(node.op, left->text_at(i), right->text_at(i));
                        }
                        return Value::make_vec_num(std::move(out));
                    }
                    if (is_sc) {
                        return Value::make_scalar_num(eval_cmp_num(node.op, left->num_at(0), right->num_at(0)));
                    }
                    std::vector<double> out(len, qnan());
                    for (std::size_t i = 0; i < len; ++i) {
                        out[i] = eval_cmp_num(node.op, left->num_at(i), right->num_at(i));
                    }
                    return Value::make_vec_num(std::move(out));
                }
                default:
                    return parse_err("Unsupported binary operator");
            }
        }

        case ExprNode::Kind::Call:
            return eval_call(node.text, node.args, ctx);
    }
    return parse_err("Internal AST error");
}

}  // namespace

// =============================================================================
//  Public API
// =============================================================================

st::core::Result<EvalResult> evaluate_expression(
    const st::model::DataBook& databook,
    std::string_view expr,
    std::size_t target_rows) {
    auto tokens = tokenize(expr);
    if (!tokens) return tokens.error();

    Parser parser(*tokens);
    auto ast = parser.parse();
    if (!ast) return ast.error();

    const EvalContext ctx{databook, false, target_rows};
    auto val = eval_node(**ast, ctx);
    if (!val) return val.error();

    EvalResult res;
    res.is_scalar = val->is_scalar;
    if (val->kind == Value::Kind::Text) {
        if (val->is_scalar) {
            res.scalar_text = val->text.empty() ? std::string{} : val->text[0];
            const std::size_t n = (target_rows > 0) ? target_rows : 1;
            res.column = st::model::Column::make_text("expr", std::vector<std::string>(n, res.scalar_text));
        } else {
            if (val->text.size() == 1) res.scalar_text = val->text[0];
            res.column = st::model::Column::make_text("expr", std::move(val->text));
        }
    } else {
        if (val->is_scalar) {
            res.scalar_value = val->num.empty() ? qnan() : val->num[0];
            const std::size_t n = (target_rows > 0) ? target_rows : 1;
            res.column = st::model::Column::make_numeric("expr", std::vector<double>(n, res.scalar_value));
        } else {
            res.scalar_value = (val->num.size() == 1) ? val->num[0] : qnan();
            res.column = st::model::Column::make_numeric("expr", std::move(val->num));
        }
    }
    return res;
}

st::core::Result<std::vector<bool>> evaluate_select(
    const st::model::DataBook& databook,
    std::string_view select_expr,
    std::size_t row_count) {
    const bool all_ws = std::all_of(select_expr.begin(), select_expr.end(), [](char ch) {
        return std::isspace(static_cast<unsigned char>(ch)) != 0;
    });
    if (all_ws) {
        return std::vector<bool>(row_count, true);
    }

    auto tokens = tokenize(select_expr);
    if (!tokens) return tokens.error();

    Parser parser(*tokens);
    auto ast = parser.parse();
    if (!ast) return ast.error();

    const EvalContext ctx{databook, true, row_count};
    auto val = eval_node(**ast, ctx);
    if (!val) return val.error();

    if (val->kind != Value::Kind::Numeric) {
        return arg_err("Select expression must evaluate to a numeric/boolean value");
    }

    std::vector<bool> mask(row_count, false);
    if (val->is_scalar) {
        const double v = val->num.empty() ? qnan() : val->num[0];
        const bool keep = !is_missing(v) && v != 0.0;
        std::fill(mask.begin(), mask.end(), keep);
        return mask;
    }

    const std::size_t limit = std::min(row_count, val->num.size());
    for (std::size_t i = 0; i < limit; ++i) {
        const double v = val->num[i];
        mask[i] = !is_missing(v) && v != 0.0;
    }
    return mask;
}

std::vector<std::string> list_builtin_operators() {
    return {
        // Algebraic operators
        "+  Addition (a + b)",
        "-  Subtraction / unary negation (a - b, -a)",
        "*  Multiplication (a * b)",
        "/  Division (a / b; division by 0 -> NaN)",
        "^  Exponentiation (a ^ b)",
        // Boolean / comparison operators
        "=  Equal (a = b)",
        "<> Not equal (a <> b)",
        "<  Less than (a < b)",
        "<= Less than or equal (a <= b)",
        ">  Greater than (a > b)",
        ">= Greater than or equal (a >= b)",
        "&  Logical AND (a & b)",
        "|  Logical OR (a | b)",
        // Select-only helpers
        "FIRST(k)  [Select] Select first k rows",
        "LAST(k)   [Select] Select last k rows",
        "RANDOM(k) [Select] Randomly select k rows",
        "ROWS(from, to) [Select] Select 1-based inclusive row range",
        // Math functions
        "ABS(x)  Absolute value",
        "SQRT(x)  Square root",
        "LOG(x)  Natural logarithm",
        "LN(x)  Natural logarithm",
        "LOG10(x)  Base-10 logarithm",
        "EXP(x)  Exponential (e^x)",
        "SIN(x)  Sine (radians)",
        "COS(x)  Cosine (radians)",
        "TAN(x)  Tangent (radians)",
        "SIND(x)  Sine (degrees)",
        "COSD(x)  Cosine (degrees)",
        "TAND(x)  Tangent (degrees)",
        "ASIN(x)  Inverse sine (radians)",
        "ACOS(x)  Inverse cosine (radians)",
        "ATAN(x)  Inverse tangent (radians)",
        "SINH(x)  Hyperbolic sine",
        "COSH(x)  Hyperbolic cosine",
        "TANH(x)  Hyperbolic tangent",
        "ASINH(x)  Inverse hyperbolic sine",
        "ACOSH(x)  Inverse hyperbolic cosine",
        "ATANH(x)  Inverse hyperbolic tangent",
        "ROUND(x[, decimals])  Round to integer or decimal places",
        "FLOOR(x)  Floor",
        "CEIL(x)  Ceiling",
        "INT(x)  Truncate to integer",
        "MOD(x, y)  Floating-point remainder",
        "POW(x, y)  Raise x to the power y",
        "SIGN(x)  Sign (-1, 0, or 1)",
        "PI()  Constant pi (3.14159265358979...)",
        // Summary / aggregation functions
        "MIN(x) / MIN(a, b, ...)  Minimum value",
        "MAX(x) / MAX(a, b, ...)  Maximum value",
        "SUM(x[, ...])  Sum of finite values",
        "AVG(x)  Arithmetic mean",
        "MEAN(x)  Arithmetic mean",
        "SD(x)  Sample standard deviation",
        "VAR(x)  Sample variance",
        "MEDIAN(x)  Median value",
        "RANGE(x)  Range (max - min)",
        "IQR(x)  Interquartile range",
        "SERROR(x)  Standard error of the mean",
        "SKEWNESS(x)  Sample skewness",
        "KURTOSIS(x)  Sample kurtosis",
        "COUNT(x)  Count of non-missing values",
        "COUNT(from, to[, by])  Generate equally spaced numeric sequence",
        // Column transformations & sequential operators
        "STANDARDIZE(x)  Z-score (x - mean) / sd",
        "RANK(x)  Sample ranks (1-based, average ties)",
        "DIFF(x[, k])  Differences x[i] - x[i-k] (default k=1)",
        "LAG(x[, k])  Lag column by k rows (default k=1)",
        "LEAD(x[, k])  Lead column by k rows (default k=1)",
        "CUMSUM(x)  Cumulative (running) sum",
        "IF(cond, a, b)  Element-wise conditional",
        "ISMISSING(x)  1 if missing, 0 otherwise",
        "ISNOTMISSING(x)  1 if non-missing, 0 otherwise",
        // Distributions & RNG
        "NORMAL(x[, mu, sigma])  Normal cumulative distribution function",
        "INVNORMAL(p[, mu, sigma])  Inverse normal CDF (quantile)",
        "UNIFORM(x[, a, b])  Uniform cumulative distribution function",
        "RNORMAL(n[, mu, sigma])  Generate n normal random values",
        "RUNIFORM(n[, min, max])  Generate n uniform random values"
    };
}

}  // namespace st::expr
