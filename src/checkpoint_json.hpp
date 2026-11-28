#pragma once

#include <charconv>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace nanoinfer::detail {

struct JsonNumber {
    std::string spelling;
};

struct Json {
    using Object = std::map<std::string, Json, std::less<>>;
    using Array = std::vector<Json>;
    std::variant<std::nullptr_t, bool, JsonNumber, std::string, Array, Object> data;

    template <typename T>
    const T& as() const {
        if (const auto* value = std::get_if<T>(&data)) {
            return *value;
        }
        throw std::invalid_argument("Unexpected type in checkpoint JSON");
    }

    template <typename T>
    T number() const {
        const auto& text = as<JsonNumber>().spelling;
        T result{};
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
        if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
            throw std::invalid_argument("Invalid or out-of-range checkpoint number: " + text);
        }
        return result;
    }
};

class CheckpointJsonParser {
public:
    explicit CheckpointJsonParser(std::string_view text) : text_(text) {}

    Json parse() {
        auto value = read_value(0);
        whitespace();
        if (position_ != text_.size()) {
            fail();
        }
        return value;
    }

private:
    [[noreturn]] void fail() const {
        throw std::invalid_argument("Invalid checkpoint JSON at byte " + std::to_string(position_));
    }

    char peek() const { return position_ < text_.size() ? text_[position_] : '\0'; }

    bool consume(char expected) {
        if (position_ == text_.size() || peek() != expected) {
            return false;
        }
        ++position_;
        return true;
    }

    void expect(char expected) {
        if (!consume(expected)) {
            fail();
        }
    }

    void whitespace() {
        while (peek() == ' ' || peek() == '\r' || peek() == '\n' || peek() == '\t') {
            ++position_;
        }
    }

    void literal(std::string_view value) {
        if (text_.substr(position_, value.size()) != value) {
            fail();
        }
        position_ += value.size();
    }

    static bool digit(char value) { return value >= '0' && value <= '9'; }

    void digits() {
        if (!digit(peek())) {
            fail();
        }
        while (digit(peek())) {
            ++position_;
        }
    }

    JsonNumber read_number() {
        const auto start = position_;
        consume('-');
        if (!consume('0')) {
            digits();
        }
        if (consume('.')) {
            digits();
        }
        if (consume('e') || consume('E')) {
            if (!consume('+')) {
                consume('-');
            }
            digits();
        }
        return {std::string(text_.substr(start, position_ - start))};
    }

    std::uint32_t hex_escape() {
        if (text_.size() - position_ < 4) {
            fail();
        }
        const char* begin = text_.data() + position_;
        std::uint32_t value{};
        const auto parsed = std::from_chars(begin, begin + 4, value, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != begin + 4) {
            fail();
        }
        position_ += 4;
        return value;
    }

    void append_unicode(std::string& output) {
        auto value = hex_escape();
        if (value >= 0xd800 && value <= 0xdbff) {
            literal("\\u");
            const auto low = hex_escape();
            if (low < 0xdc00 || low > 0xdfff) {
                fail();
            }
            value = 0x10000 + ((value - 0xd800) << 10) + (low - 0xdc00);
        } else if (value >= 0xdc00 && value <= 0xdfff) {
            fail();
        }
        const auto continuation = [&](unsigned shift) {
            output.push_back(static_cast<char>(0x80 | ((value >> shift) & 0x3f)));
        };
        if (value < 0x80) {
            output.push_back(static_cast<char>(value));
            return;
        }
        if (value < 0x800) {
            output.push_back(static_cast<char>(0xc0 | (value >> 6)));
        } else if (value < 0x10000) {
            output.push_back(static_cast<char>(0xe0 | (value >> 12)));
            continuation(6);
        } else {
            output.push_back(static_cast<char>(0xf0 | (value >> 18)));
            continuation(12);
            continuation(6);
        }
        continuation(0);
    }

    std::string read_string() {
        expect('"');
        std::string result;
        while (!consume('"')) {
            if (static_cast<unsigned char>(peek()) < 0x20) {
                fail();
            }
            const char ch = text_[position_++];
            if (ch != '\\') {
                result.push_back(ch);
                continue;
            }
            const char escaped = peek();
            switch (escaped) {
                case '"': case '\\': case '/': result.push_back(escaped); ++position_; break;
                case 'b': result.push_back('\b'); ++position_; break;
                case 'f': result.push_back('\f'); ++position_; break;
                case 'n': result.push_back('\n'); ++position_; break;
                case 'r': result.push_back('\r'); ++position_; break;
                case 't': result.push_back('\t'); ++position_; break;
                case 'u': ++position_; append_unicode(result); break;
                default: fail();
            }
        }
        return result;
    }

    Json::Object read_object(unsigned depth) {
        Json::Object result;
        whitespace();
        if (consume('}')) {
            return result;
        }
        do {
            whitespace();
            auto key = read_string();
            whitespace();
            expect(':');
            if (!result.emplace(std::move(key), read_value(depth)).second) {
                throw std::invalid_argument("Duplicate name in checkpoint JSON");
            }
            whitespace();
        } while (consume(','));
        expect('}');
        return result;
    }

    Json::Array read_array(unsigned depth) {
        Json::Array result;
        whitespace();
        if (consume(']')) {
            return result;
        }
        do {
            result.emplace_back(read_value(depth));
            whitespace();
        } while (consume(','));
        expect(']');
        return result;
    }

    Json read_value(unsigned depth) {
        if (depth >= 64) {
            fail();
        }
        whitespace();
        switch (peek()) {
            case '{': ++position_; return Json{read_object(depth + 1)};
            case '[': ++position_; return Json{read_array(depth + 1)};
            case '"': return Json{read_string()};
            case 't': literal("true"); return Json{true};
            case 'f': literal("false"); return Json{false};
            case 'n': literal("null"); return Json{nullptr};
            default: return Json{read_number()};
        }
    }

    std::string_view text_;
    std::size_t position_ = 0;
};

inline const Json& required(const Json::Object& object, std::string_view key) {
    const auto field = object.find(key);
    if (field == object.end()) {
        throw std::invalid_argument("Missing checkpoint JSON field: " + std::string(key));
    }
    return field->second;
}

}  // namespace nanoinfer::detail
