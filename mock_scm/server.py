#!/usr/bin/env python3
"""Serves this directory on localhost: scm.html, the Cell information page
viz.py shows in Scan mode (viz.py fills in its table itself).

    python3 mock_scm/server.py [PORT]     (default 8765, on 127.0.0.1)
"""

import argparse
import functools
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        # Browsers check for a newer page every time, rather than reuse one
        # they cached from an older version.
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):   # quiet: no line per page load
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("port", nargs="?", type=int, default=8765)
    ap.add_argument("--bind", default="127.0.0.1")
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.bind, args.port),
                                 functools.partial(Handler, directory=HERE))
    print(f"Cell information page on http://{args.bind}:{args.port}/scm.html", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
