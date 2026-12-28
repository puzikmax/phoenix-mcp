// Minimal JSON value / parser used by the npu-encoder daemon (no external deps).
#pragma once

#include <map>
#include <string>
#include <vector>

namespace json {

struct Value {
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<Value> arr;
  std::map<std::string, Value> obj;

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_number() const { return type == Type::Number; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  const Value* find(const std::string& key) const;
  // Integer view of a number (truncates toward 0). Returns `def` if not a number.
  long long as_int(long long def = 0) const;
};

// Parses a complete JSON document. On failure returns false and sets `err`.
bool parse(const std::string& text, Value& out, std::string& err);

// Escapes `s` for embedding inside a JSON string literal (without quotes).
std::string escape_string(const std::string& s);

}  // namespace json
