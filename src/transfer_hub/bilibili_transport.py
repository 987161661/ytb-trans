from __future__ import annotations

import ipaddress
import json
import select
import socket
import socketserver
import threading
from collections.abc import Callable
from typing import Any

import requests
import urllib3


Resolver = Callable[[str], list[str]]


class DohResolver:
    def __init__(
        self,
        *,
        upstream_proxy: str = "",
        endpoint: str = "https://dns.alidns.com/resolve",
        bootstrap_addresses: tuple[str, ...] = ("223.6.6.6", "223.5.5.5"),
    ):
        self.upstream_proxy = upstream_proxy
        self.endpoint = endpoint
        self.bootstrap_addresses = bootstrap_addresses
        self._cache: dict[str, list[str]] = {}

    def __call__(self, host: str) -> list[str]:
        cached = self._cache.get(host)
        if cached:
            return list(cached)
        payload = self._query(host)
        addresses = []
        for answer in payload.get("Answer", []):
            if int(answer.get("type") or 0) != 1:
                continue
            value = str(answer.get("data") or "").strip()
            try:
                address = ipaddress.ip_address(value)
            except ValueError:
                continue
            if address.version == 4 and not address in ipaddress.ip_network(
                "198.18.0.0/15"
            ):
                addresses.append(value)
        if not addresses:
            raise OSError(f"DoH returned no routable IPv4 address for {host}")
        self._cache[host] = addresses
        return list(addresses)

    def _query(self, host: str) -> dict[str, Any]:
        path = f"/resolve?name={host}&type=A"
        for address in self.bootstrap_addresses:
            try:
                pool = urllib3.HTTPSConnectionPool(
                    address,
                    port=443,
                    server_hostname="dns.alidns.com",
                    assert_hostname="dns.alidns.com",
                    timeout=urllib3.Timeout(connect=5, read=10),
                    retries=False,
                )
                response = pool.request(
                    "GET",
                    path,
                    headers={
                        "Host": "dns.alidns.com",
                        "Accept": "application/dns-json",
                    },
                )
                if response.status == 200:
                    return json.loads(response.data)
            except (OSError, ValueError, urllib3.exceptions.HTTPError):
                continue
        proxy = (
            {"http": self.upstream_proxy, "https": self.upstream_proxy}
            if self.upstream_proxy
            else None
        )
        response = requests.get(
            self.endpoint,
            params={"name": host, "type": "A"},
            headers={"Accept": "application/dns-json"},
            proxies=proxy,
            timeout=15,
        )
        response.raise_for_status()
        return response.json()


class _ThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class ResolvedConnectProxy:
    def __init__(
        self,
        *,
        resolver: Resolver,
        bind_host: str = "127.0.0.1",
        connect_timeout: float = 10,
    ):
        self.resolver = resolver
        self.bind_host = bind_host
        self.connect_timeout = connect_timeout
        self._server: _ThreadingTCPServer | None = None
        self._thread: threading.Thread | None = None
        self._healthy_addresses: dict[tuple[str, int], str] = {}

    @property
    def address(self) -> tuple[str, int]:
        if self._server is None:
            raise RuntimeError("CONNECT proxy is not running")
        host, port = self._server.server_address
        return str(host), int(port)

    @property
    def url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}"

    def __enter__(self) -> ResolvedConnectProxy:
        proxy = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                proxy._handle(self.request)

        self._server = _ThreadingTCPServer((self.bind_host, 0), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="bilibili-connect-proxy",
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._server = None
        self._thread = None

    def _handle(self, client: socket.socket) -> None:
        upstream: socket.socket | None = None
        try:
            header = self._read_header(client)
            request_line = header.split(b"\r\n", 1)[0].decode(
                "ascii", errors="replace"
            )
            method, target, _version = request_line.split(" ", 2)
            if method.upper() != "CONNECT":
                client.sendall(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
                return
            host, separator, port_text = target.rpartition(":")
            if not separator or not host:
                raise ValueError("invalid CONNECT target")
            port = int(port_text)
            addresses = self._ordered_addresses(host, port)
            last_error: OSError | None = None
            for address in addresses:
                try:
                    upstream = socket.create_connection(
                        (address, port), timeout=self.connect_timeout
                    )
                    break
                except OSError as exc:
                    last_error = exc
            if upstream is None:
                raise last_error or OSError("no upstream address connected")
            client.sendall(
                b"HTTP/1.1 200 Connection Established\r\n"
                b"Proxy-Agent: transfer-hub\r\n\r\n"
            )
            if port == 443:
                initial = client.recv(1024 * 1024)
                if not initial:
                    raise ConnectionError("client closed before TLS handshake")
                remaining = [
                    item
                    for item in addresses
                    if item != upstream.getpeername()[0]
                ]
                while True:
                    try:
                        upstream.sendall(initial)
                        upstream.settimeout(self.connect_timeout)
                        first_response = upstream.recv(1024 * 1024)
                        if not first_response or first_response[:1] == b"\x15":
                            raise ConnectionError("upstream rejected TLS handshake")
                        self._healthy_addresses[(host, port)] = (
                            upstream.getpeername()[0]
                        )
                        client.sendall(first_response)
                        break
                    except OSError as exc:
                        last_error = exc
                        upstream.close()
                        upstream = None
                        while remaining and upstream is None:
                            address = remaining.pop(0)
                            try:
                                upstream = socket.create_connection(
                                    (address, port),
                                    timeout=self.connect_timeout,
                                )
                            except OSError as connect_exc:
                                last_error = connect_exc
                        if upstream is None:
                            raise last_error or OSError(
                                "no upstream accepted TLS handshake"
                            )
            self._relay(client, upstream)
        except (OSError, ValueError):
            try:
                client.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            except OSError:
                pass
        finally:
            if upstream is not None:
                upstream.close()

    def _ordered_addresses(self, host: str, port: int) -> list[str]:
        addresses = self.resolver(host)
        cached = self._healthy_addresses.get((host, port))
        if cached in addresses:
            return [cached, *(item for item in addresses if item != cached)]
        return addresses

    @staticmethod
    def _read_header(client: socket.socket) -> bytes:
        client.settimeout(15)
        chunks = bytearray()
        while b"\r\n\r\n" not in chunks:
            data = client.recv(4096)
            if not data:
                raise ConnectionError("client closed before CONNECT header")
            chunks.extend(data)
            if len(chunks) > 65536:
                raise ValueError("CONNECT header is too large")
        return bytes(chunks)

    @staticmethod
    def _relay(client: socket.socket, upstream: socket.socket) -> None:
        client.settimeout(None)
        upstream.settimeout(None)
        sockets = [client, upstream]
        while True:
            readable, _, _ = select.select(sockets, [], [], 30)
            if not readable:
                continue
            for source in readable:
                data = source.recv(1024 * 1024)
                if not data:
                    return
                destination = upstream if source is client else client
                destination.sendall(data)
