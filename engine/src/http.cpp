#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include "http.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>

namespace {

const char* status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    default: return "Error";
  }
}

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
  return s.substr(a, b - a);
}

bool send_all(SOCKET s, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    int n = send(s, data + off, static_cast<int>(std::min<size_t>(len - off, 1u << 20)), 0);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

}  // namespace

HttpServer::HttpServer() = default;

HttpServer::~HttpServer() { close(); }

bool HttpServer::listen(const std::string& host, int port, std::string& err) {
  close();
  WSADATA wsa;
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
    err = "WSAStartup failed";
    return false;
  }
  SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (s == INVALID_SOCKET) {
    err = "socket() failed: " + std::to_string(WSAGetLastError());
    WSACleanup();
    return false;
  }
  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<u_short>(port));
  if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    err = "bad listen host: " + host;
    closesocket(s);
    WSACleanup();
    return false;
  }
  if (bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
    err = "bind " + host + ":" + std::to_string(port) + " failed: " +
          std::to_string(WSAGetLastError());
    closesocket(s);
    WSACleanup();
    return false;
  }
  if (::listen(s, 32) == SOCKET_ERROR) {
    err = "listen() failed: " + std::to_string(WSAGetLastError());
    closesocket(s);
    WSACleanup();
    return false;
  }
  // Bound port (allows --port 0 in tests).
  sockaddr_in actual;
  int alen = sizeof(actual);
  if (getsockname(s, reinterpret_cast<sockaddr*>(&actual), &alen) == 0) {
    port_ = ntohs(actual.sin_port);
  } else {
    port_ = port;
  }
  sock_ = static_cast<unsigned long long>(s);
  return true;
}

void HttpServer::serve(const Handler& handler, volatile bool* stop_flag) {
  if (sock_ == ~0ull) return;
  SOCKET ls = static_cast<SOCKET>(sock_);
  while (!*stop_flag) {
    SOCKET c = accept(ls, nullptr, nullptr);
    if (c == INVALID_SOCKET) {
      if (*stop_flag) break;
      continue;
    }
    DWORD timeout_ms = 15000;
    setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout_ms),
               sizeof(timeout_ms));

    std::string data;
    char buf[8192];
    size_t header_end = std::string::npos;
    bool too_big = false;
    while ((header_end = data.find("\r\n\r\n")) == std::string::npos) {
      int n = recv(c, buf, sizeof(buf), 0);
      if (n <= 0) break;
      data.append(buf, static_cast<size_t>(n));
      if (data.size() > (64u << 10)) {
        too_big = true;
        break;
      }
    }
    if (header_end == std::string::npos) {
      if (too_big) {
        HttpResponse r;
        r.status = 413;
        r.body = "{\"ok\":false,\"error\":\"request headers too large\"}";
        std::string out = "HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\n";
        out += "Content-Length: " + std::to_string(r.body.size()) + "\r\nConnection: close\r\n\r\n";
        out += r.body;
        send_all(c, out.data(), out.size());
      }
      closesocket(c);
      continue;
    }

    // Request line + headers.
    const std::string head = data.substr(0, header_end);
    const size_t line_end = head.find("\r\n");
    const std::string request_line = head.substr(0, line_end == std::string::npos ? head.size() : line_end);
    size_t sp1 = request_line.find(' ');
    size_t sp2 = sp1 == std::string::npos ? std::string::npos : request_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
      closesocket(c);
      continue;
    }
    HttpRequest req;
    req.method = request_line.substr(0, sp1);
    std::string target = request_line.substr(sp1 + 1, sp2 - sp1 - 1);
    const size_t qpos = target.find('?');
    req.path = qpos == std::string::npos ? target : target.substr(0, qpos);
    req.body = data.substr(header_end + 4);

    size_t content_length = 0;
    bool has_len = false;
    size_t pos = (line_end == std::string::npos) ? head.size() : line_end + 2;
    while (pos < head.size()) {
      size_t next = head.find("\r\n", pos);
      const std::string line = head.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
      const size_t colon = line.find(':');
      if (colon != std::string::npos) {
        const std::string key = lower(trim(line.substr(0, colon)));
        const std::string val = trim(line.substr(colon + 1));
        if (key == "content-length") {
          has_len = true;
          try {
            content_length = static_cast<size_t>(std::stoull(val));
          } catch (...) {
            content_length = 0;
          }
        }
      }
      if (next == std::string::npos) break;
      pos = next + 2;
    }

    HttpResponse resp;
    bool read_ok = true;
    if (has_len && content_length > (64u << 20)) {
      resp.status = 413;
      resp.body = "{\"ok\":false,\"error\":\"body too large\"}";
      read_ok = false;
    } else if (has_len) {
      while (req.body.size() < content_length) {
        int n = recv(c, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.body.append(buf, static_cast<size_t>(n));
      }
      if (req.body.size() < content_length) {
        resp.status = 400;
        resp.body = "{\"ok\":false,\"error\":\"incomplete request body\"}";
        read_ok = false;
      } else if (req.body.size() > content_length) {
        req.body.resize(content_length);
      }
    }

    if (read_ok) {
      try {
        resp = handler(req);
      } catch (const std::exception& e) {
        resp = HttpResponse();
        resp.status = 500;
        resp.body = std::string("{\"ok\":false,\"error\":\"") + e.what() + "\"}";
      } catch (...) {
        resp = HttpResponse();
        resp.status = 500;
        resp.body = "{\"ok\":false,\"error\":\"internal error\"}";
      }
    }

    std::string out = "HTTP/1.1 " + std::to_string(resp.status) + " " + status_text(resp.status) +
                      "\r\nContent-Type: " + resp.content_type +
                      "\r\nContent-Length: " + std::to_string(resp.body.size()) +
                      "\r\nConnection: close\r\n\r\n";
    out += resp.body;
    send_all(c, out.data(), out.size());
    shutdown(c, SD_SEND);
    closesocket(c);
  }
}

void HttpServer::close() {
  if (sock_ != ~0ull) {
    closesocket(static_cast<SOCKET>(sock_));
    sock_ = ~0ull;
    WSACleanup();
  }
}
