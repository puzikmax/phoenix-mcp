// Minimal blocking HTTP/1.1 server (127.0.0.1 only, one request per connection).
#pragma once

#include <functional>
#include <string>

struct HttpRequest {
  std::string method;
  std::string path;
  std::string body;
};

struct HttpResponse {
  int status = 200;
  std::string content_type = "application/json";
  std::string body;
};

class HttpServer {
 public:
  using Handler = std::function<HttpResponse(const HttpRequest&)>;

  HttpServer();
  ~HttpServer();
  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  bool listen(const std::string& host, int port, std::string& err);
  void serve(const Handler& handler, volatile bool* stop_flag);
  void close();
  int port() const { return port_; }

 private:
  unsigned long long sock_ = ~0ull;
  int port_ = 0;
};
