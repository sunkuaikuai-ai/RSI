# SPDX-License-Identifier: Apache-2.0
"""A deliberately tiny HTTP process for controller contracts; never a model."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import sys


def main():
    port, name, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3]

    class Handler(BaseHTTPRequestHandler):
        def send(self, value):
            body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.send({"data": [{"id": "foreign" if mode == "foreign" else name}]})

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = data["messages"][0]["content"]
            text = "BLUEBIRD42" if "secret passphrase" in prompt else "4" if "2 + 2" in prompt else "Hello ocean."
            self.send({"choices": [{"message": {"content": text},
                                     "finish_reason": "length" if mode == "truncated" else "stop"}],
                       "usage": {"prompt_tokens": 12 if mode == "short-context" else 3000}})

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
