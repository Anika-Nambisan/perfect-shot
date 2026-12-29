#!/usr/bin/env python3
"""Run the app over HTTPS so a phone on the same Wi-Fi is allowed to use its camera.

Creates a self-signed certificate in data/certs/ the first time. Your phone will warn
that it is not trusted; that is expected for a certificate you made yourself.
"""
import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CERTS = ROOT / "data" / "certs"


def lan_address() -> str:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("10.255.255.255", 1))  # sends nothing; only picks the network interface
        return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        probe.close()


def make_certificate(address: str) -> tuple[Path, Path]:
    CERTS.mkdir(parents=True, exist_ok=True)
    cert, key = CERTS / f"{address}.crt", CERTS / f"{address}.key"
    if not (cert.exists() and key.exists()):
        old = os.umask(0o077)  # the private key is readable by you only
        try:
            subprocess.run(
                ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365",
                 "-keyout", str(key), "-out", str(cert), "-subj", "/CN=The Perfect Shot (local)",
                 "-addext", f"subjectAltName=IP:{address},IP:127.0.0.1,DNS:localhost",
                 "-addext", "extendedKeyUsage=serverAuth"],
                check=True, capture_output=True)
        finally:
            os.umask(old)
    return cert, key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8443)
    args = parser.parse_args()
    address = lan_address()
    cert, key = make_certificate(address)
    print(f"\nOn your phone (same Wi-Fi), open:  https://{address}:{args.port}")
    print("There is no login: anyone on this network can use the app while it runs.\n")
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=args.port, ssl_certfile=str(cert), ssl_keyfile=str(key))


if __name__ == "__main__":
    main()
