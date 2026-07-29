import socket
import socketserver
import threading

from transfer_hub.bilibili_transport import ResolvedConnectProxy


class _EchoHandler(socketserver.BaseRequestHandler):
    def handle(self):
        while data := self.request.recv(4096):
            self.request.sendall(data)


def test_connect_proxy_uses_explicit_resolver_instead_of_fake_ip_dns():
    echo = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _EchoHandler)
    echo_thread = threading.Thread(target=echo.serve_forever, daemon=True)
    echo_thread.start()
    resolved_hosts = []

    def resolver(host):
        resolved_hosts.append(host)
        return ["127.0.0.1"]

    try:
        with ResolvedConnectProxy(resolver=resolver) as proxy:
            with socket.create_connection(proxy.address, timeout=3) as client:
                request = (
                    f"CONNECT member.bilibili.com:{echo.server_address[1]} "
                    "HTTP/1.1\r\nHost: member.bilibili.com\r\n\r\n"
                )
                client.sendall(request.encode("ascii"))
                response = client.recv(4096)
                assert b"200 Connection Established" in response
                client.sendall(b"transport-ok")
                assert client.recv(4096) == b"transport-ok"
    finally:
        echo.shutdown()
        echo.server_close()
        echo_thread.join(timeout=3)

    assert resolved_hosts == ["member.bilibili.com"]
