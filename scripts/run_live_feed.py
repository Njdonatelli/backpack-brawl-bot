"""Standalone launcher for the BBB Game Boy live thought feed server."""

from __future__ import annotations

import argparse

from backpack_brawl_bot.api.live_feed import create_live_feed_server, get_lan_ip


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BBB Game Boy live thought feed server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", default="emulator-5554")
    args = parser.parse_args()
    srv = create_live_feed_server(host=args.host, port=args.port, device_serial=args.device)
    lan = get_lan_ip()
    print(f"LOCAL: http://127.0.0.1:{args.port}/live", flush=True)
    if lan:
        print(f"LAN:   http://{lan}:{args.port}/live", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
