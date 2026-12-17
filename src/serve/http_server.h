#pragma once
// HTTP server front-end (cpp-httplib, MIT, third_party/httplib): routes OpenAI and Ollama endpoints to serve::Api,
// streams SSE responses, and enforces API-key authentication. Bound to localhost by default; binding to any non-loopback
// address requires an API key (start() refuses otherwise). Makes no outbound network connections; logs remain local.
#include <functional>
#include <memory>
#include <string>

namespace vx::serve {

class Api;
struct HttpReply;

struct HttpConfig {
  std::string host = "127.0.0.1";
  int port = 8080;              // 0 = any free port (tests)
  std::string api_key;          // required unless host is a loopback address
  std::string cors_allow_origin;  // "" = block cross-origin browser requests on unauthenticated localhost
  int threads = 32;             // connection threads (each streaming request holds one)
  int header_read_timeout_ms = 10000;  // monotonic total deadline from request line to end of headers (Slowloris guard)
  std::string access_log;       // file for one line per request ("" = none)
};

bool is_loopback(const std::string& host);

class HttpServer {
 public:
  HttpServer(Api& api, const HttpConfig& c);
  ~HttpServer();
  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;
  void start();          // binds and serves on a thread; throws if the address is refused or busy
  void stop();
  int port() const;      // the bound port
  void wait();           // until stop()
  // v0.5.0 M6-C: Live model hot-swap (`POST /v1/models/swap`). Handler receives the JSON body and a `publish(Api*)`
  // callback invoked under exclusive lock once the old model has drained and the new model is ready.
  using SwapFn = std::function<HttpReply(const std::string& body, std::function<void(Api*)> publish)>;
  void set_swap_handler(SwapFn fn);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vx::serve
