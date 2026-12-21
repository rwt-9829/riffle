// Minimal JSON reader/writer sufficient for solver configs and reports.
#pragma once
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nlhe {

struct Json {
  enum Type { kNull, kBool, kNumber, kString, kArray, kObject } type = kNull;
  bool b = false;
  double num = 0;
  std::string str;
  std::vector<Json> arr;
  std::map<std::string, Json> obj;

  bool has(const std::string& k) const { return type == kObject && obj.count(k); }
  const Json& at(const std::string& k) const {
    auto it = obj.find(k);
    if (type != kObject || it == obj.end()) throw std::runtime_error("json: missing key " + k);
    return it->second;
  }
  const Json& operator[](size_t i) const { return arr.at(i); }
  size_t size() const { return type == kArray ? arr.size() : obj.size(); }
  int as_int() const { return static_cast<int>(num); }
  double get_num(const std::string& k, double dflt) const { return has(k) ? at(k).num : dflt; }
  int get_int(const std::string& k, int dflt) const { return has(k) ? at(k).as_int() : dflt; }
  bool get_bool(const std::string& k, bool dflt) const { return has(k) ? at(k).b : dflt; }
  std::string get_str(const std::string& k, const std::string& dflt) const {
    return has(k) ? at(k).str : dflt;
  }

  static Json parse(const std::string& text) {
    size_t i = 0;
    Json j = parse_value(text, i);
    skip(text, i);
    if (i != text.size()) throw std::runtime_error("json: trailing data");
    return j;
  }

 private:
  static void skip(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  }
  static Json parse_value(const std::string& s, size_t& i) {
    skip(s, i);
    if (i >= s.size()) throw std::runtime_error("json: unexpected end");
    Json j;
    char c = s[i];
    if (c == '{') {
      j.type = kObject;
      ++i;
      skip(s, i);
      if (s[i] == '}') { ++i; return j; }
      while (true) {
        skip(s, i);
        Json k = parse_value(s, i);
        skip(s, i);
        if (s[i] != ':') throw std::runtime_error("json: expected ':'");
        ++i;
        j.obj[k.str] = parse_value(s, i);
        skip(s, i);
        if (s[i] == ',') { ++i; continue; }
        if (s[i] == '}') { ++i; break; }
        throw std::runtime_error("json: expected ',' or '}'");
      }
    } else if (c == '[') {
      j.type = kArray;
      ++i;
      skip(s, i);
      if (s[i] == ']') { ++i; return j; }
      while (true) {
        j.arr.push_back(parse_value(s, i));
        skip(s, i);
        if (s[i] == ',') { ++i; continue; }
        if (s[i] == ']') { ++i; break; }
        throw std::runtime_error("json: expected ',' or ']'");
      }
    } else if (c == '"') {
      j.type = kString;
      ++i;
      while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\') { ++i; }
        if (i >= s.size()) break;
        j.str += s[i++];
      }
      if (i >= s.size()) throw std::runtime_error("json: unterminated string");
      ++i;
    } else if (s.compare(i, 4, "true") == 0) {
      j.type = kBool; j.b = true; i += 4;
    } else if (s.compare(i, 5, "false") == 0) {
      j.type = kBool; j.b = false; i += 5;
    } else if (s.compare(i, 4, "null") == 0) {
      i += 4;
    } else {
      j.type = kNumber;
      const char* start = s.c_str() + i;
      char* end = nullptr;
      j.num = std::strtod(start, &end);
      if (end == start) throw std::runtime_error("json: bad number");
      i += static_cast<size_t>(end - start);
    }
    return j;
  }
};

inline std::string json_escape(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (static_cast<unsigned char>(c) < 0x20) {  // control characters (e.g. a newline in an argument)
      char buf[8];
      std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned char>(c));
      o += buf;
      continue;
    }
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o + "\"";
}

}  // namespace nlhe
