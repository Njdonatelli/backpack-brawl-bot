"""Standalone launcher for the BBB Live video viewer server."""

from __future__ import annotations

import argparse

from backpack_brawl_bot.api.live_feed import create_live_feed_server, get_lan_ip
from backpack_brawl_bot.automation.device_target import resolve_device_serial


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BBB Live device video viewer server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", default=None, help="ADB serial. Default: BBB_DEVICE env, then config/device.yaml, then emulator-5554.")
    args = parser.parse_args()
    srv = create_live_feed_server(
        host=args.host,
        port=args.port,
        device_serial=resolve_device_serial(args.device),
    )
    lan = get_lan_ip()
    print(f"LOCAL: http://127.0.0.1:{args.port}/live", flush=True)
    if args.host == "0.0.0.0" and lan:
        print(f"LAN:   http://{lan}:{args.port}/live", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
