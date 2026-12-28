#include "json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace json {

const Value* Value::find(const std::string& key) const {
  if (type != Type::Object) return nullptr;
  auto it = obj.find(key);
  return it == obj.end() ? nullptr : &it->second;
}

long long Value::as_int(long long def) const {
  if (type != Type::Number) return def;
  return static_cast<long long>(num);
}

std::string escape_string(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

namespace {

void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

struct Parser {
  const char* s = nullptr;
  size_t n = 0;
  size_t i = 0;
  std::string err;

  bool fail(const char* msg) {
    if (err.empty()) {
      err = msg;
      err += " at offset ";
      err += std::to_string(i);
    }
    return false;
  }

  void ws() {
    while (i < n) {
      char c = s[i];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++i;
      else break;
    }
  }

  int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  }

  bool parse_hex4(uint32_t& out) {
    if (n - i < 4) return fail("truncated \\u escape");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      int h = hex_val(s[i + k]);
      if (h < 0) return fail("bad \\u escape");
      v = (v << 4) | static_cast<uint32_t>(h);
    }
    i += 4;
    out = v;
    return true;
  }

  bool parse_string(std::string& out) {
    if (i >= n || s[i] != '"') return fail("expected '\"'");
    ++i;
    out.clear();
    while (i < n) {
      unsigned char c = static_cast<unsigned char>(s[i++]);
      if (c == '"') return true;
      if (c < 0x20) return fail("control char in string");
      if (c != '\\') {
        out.push_back(static_cast<char>(c));
        continue;
      }
      if (i >= n) return fail("truncated escape");
      char e = s[i++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!parse_hex4(cp)) return false;
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            // High surrogate: expect a following low surrogate.
            if (i + 1 < n && s[i] == '\\' && s[i + 1] == 'u') {
              size_t save = i;
              i += 2;
              uint32_t lo = 0;
              if (!parse_hex4(lo)) return false;
              if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
              } else {
                i = save;
                cp = 0xFFFD;
              }
            } else {
              cp = 0xFFFD;
            }
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            cp = 0xFFFD;
          }
          append_utf8(out, cp);
          break;
        }
        default: return fail("bad escape");
      }
    }
    return fail("unterminated string");
  }

  bool parse_number(Value& v) {
    size_t start = i;
    if (i < n && (s[i] == '-' || s[i] == '+')) ++i;
    bool digits = false;
    while (i < n && s[i] >= '0' && s[i] <= '9') { ++i; digits = true; }
    if (i < n && s[i] == '.') {
      ++i;
      while (i < n && s[i] >= '0' && s[i] <= '9') { ++i; digits = true; }
    }
    if (!digits) return fail("bad number");
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
      size_t save = i;
      ++i;
      if (i < n && (s[i] == '-' || s[i] == '+')) ++i;
      bool ed = false;
      while (i < n && s[i] >= '0' && s[i] <= '9') { ++i; ed = true; }
      if (!ed) { i = save; return fail("bad exponent"); }
    }
    std::string tmp(s + start, i - start);
    char* endp = nullptr;
    double d = std::strtod(tmp.c_str(), &endp);
    if (!endp || *endp != '\0') return fail("bad number text");
    v.type = Value::Type::Number;
    v.num = d;
    return true;
  }

  bool parse_literal(const char* lit, size_t len) {
    if (n - i < len || std::memcmp(s + i, lit, len) != 0) return fail("bad literal");
    i += len;
    return true;
  }

  bool parse_value(Value& v, int depth) {
    if (depth > 64) return fail("nesting too deep");
    ws();
    if (i >= n) return fail("unexpected end of input");
    char c = s[i];
    switch (c) {
      case '{': return parse_object(v, depth);
      case '[': return parse_array(v, depth);
      case '"':
        v.type = Value::Type::String;
        return parse_string(v.str);
      case 't':
        if (!parse_literal("true", 4)) return false;
        v.type = Value::Type::Bool;
        v.b = true;
        return true;
      case 'f':
        if (!parse_literal("false", 5)) return false;
        v.type = Value::Type::Bool;
        v.b = false;
        return true;
      case 'n':
        if (!parse_literal("null", 4)) return false;
        v.type = Value::Type::Null;
        return true;
      default:
        v = Value();
        return parse_number(v);
    }
  }

  bool parse_array(Value& v, int depth) {
    ++i;  // '['
    v.type = Value::Type::Array;
    v.arr.clear();
    ws();
    if (i < n && s[i] == ']') { ++i; return true; }
    for (;;) {
      Value item;
      if (!parse_value(item, depth + 1)) return false;
      v.arr.push_back(std::move(item));
      ws();
      if (i >= n) return fail("unterminated array");
      if (s[i] == ',') { ++i; continue; }
      if (s[i] == ']') { ++i; return true; }
      return fail("expected ',' or ']'");
    }
  }

  bool parse_object(Value& v, int depth) {
    ++i;  // '{'
    v.type = Value::Type::Object;
    v.obj.clear();
    ws();
    if (i < n && s[i] == '}') { ++i; return true; }
    for (;;) {
      ws();
      std::string key;
      if (!parse_string(key)) return false;
      ws();
      if (i >= n || s[i] != ':') return fail("expected ':'");
      ++i;
      Value val;
      if (!parse_value(val, depth + 1)) return false;
      v.obj.emplace(std::move(key), std::move(val));
      ws();
      if (i >= n) return fail("unterminated object");
      if (s[i] == ',') { ++i; continue; }
      if (s[i] == '}') { ++i; return true; }
      return fail("expected ',' or '}'");
    }
  }
};

}  // namespace

bool parse(const std::string& text, Value& out, std::string& err) {
  Parser p;
  p.s = text.data();
  p.n = text.size();
  p.i = 0;
  out = Value();
  if (!p.parse_value(out, 0)) {
    err = p.err;
    return false;
  }
  p.ws();
  if (p.i != p.n) {
    err = "trailing data at offset " + std::to_string(p.i);
    return false;
  }
  return true;
}

}  // namespace json
