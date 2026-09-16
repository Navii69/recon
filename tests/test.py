import os
import queue
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "netcore"))

from core.config import MAX_HEADER_SIZE, TIMEOUT, WORKERS, ScanConfig
from core.formatter.html import html_result, render_value
from core.formatter.json import json_result
from core.formatter.terminal import get_results
from core.models import Job, JobScope, Result, ScanContext, Status
from core.plugin_manager import PluginManager
from plugins.http import HTTP
from plugins.revdns import RevDNS
from plugins.service_detection import Service_Detection
from plugins.tcp_connect import TCP_Connect


class FakeSocket:
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.sent = []
        self.closed = False
        self.timeout = None

    def settimeout(self, value):
        self.timeout = value

    def connect(self, address):
        self.address = address

    def sendall(self, data):
        self.sent.append(data)

    def recv(self, _size):
        return self.responses.pop(0) if self.responses else b""

    def close(self):
        self.closed = True


class PortPlugin:
    scope = JobScope.PORT
    calls = []

    def execute(self, context):
        self.calls.append(context.job.port)


class HostPlugin:
    scope = JobScope.HOST
    calls = []

    def execute(self, context):
        self.calls.append(context.job.target)


class ConfigAndManagerTests(unittest.TestCase):
    def setUp(self):
        PortPlugin.calls = []
        HostPlugin.calls = []

    def test_scan_config_defaults_match_constants(self):
        config = ScanConfig()
        self.assertEqual((config.timeout, config.worker, config.header_size),
                         (TIMEOUT, WORKERS, MAX_HEADER_SIZE))
        self.assertFalse(config.verbose)

    def test_scan_config_accepts_overrides(self):
        config = ScanConfig(timeout=10, worker=2, header_size=512, verbose=True)
        self.assertEqual((config.timeout, config.worker, config.header_size), (10, 2, 512))
        self.assertTrue(config.verbose)

    def test_plugin_manager_honors_scope_and_closes_socket(self):
        context = ScanContext(ScanConfig(), Job(JobScope.PORT, "example.test", 443),
                              Result("example.test", 443))
        context.sock = FakeSocket()
        PluginManager([PortPlugin, HostPlugin]).execute(context)
        self.assertEqual(PortPlugin.calls, [443])
        self.assertEqual(HostPlugin.calls, [])
        self.assertTrue(context.sock.closed)

    def test_plugin_manager_skips_closed_port(self):
        context = ScanContext(ScanConfig(), Job(JobScope.PORT, "example.test", 443),
                              Result("example.test", 443, status=Status.CLOSED))
        context.sock = FakeSocket()
        PluginManager([PortPlugin]).execute(context)
        self.assertEqual(PortPlugin.calls, [])
        self.assertTrue(context.sock.closed)


class FormatterTests(unittest.TestCase):
    def test_json_result_serializes_status(self):
        document = json_result([Result("example.test", 443, status=Status.OPEN)])
        self.assertEqual(document["target"], "example.test")
        self.assertEqual(document["intel"][0]["status"], "Open")

    def test_json_result_handles_empty_results(self):
        self.assertEqual(json_result([]), {"target": "", "intel": []})

    def test_html_formatter_escapes_nested_values(self):
        self.assertIn("&lt;nginx&gt;", render_value({"server": ["<nginx>"]}))
        report = html_result([Result("example.test", 80, plg_data={"http": {"server": "nginx"}}, status=Status.OPEN)])
        self.assertIn("nginx", report)
        self.assertIn("Open", report)

    def test_terminal_formatter_sorts_ports(self):
        results = queue.Queue()
        results.put(Result("example.test", 443, status=Status.OPEN))
        results.put(Result("example.test", 80, status=Status.CLOSED))
        self.assertEqual([result.port for result in get_results(results)], [80, 443])


class PluginTests(unittest.TestCase):
    def test_http_builds_request_and_parses_response(self):
        plugin = HTTP()
        sock = FakeSocket()
        plugin.send_request("example.test", sock)
        self.assertEqual(sock.sent, [b"GET / HTTP/1.1\r\nHost: example.test\r\nConnection: close\r\n\r\n"])
        parsed = plugin.parse_response(b"HTTP/1.1 201 Created\r\nServer: nginx\r\n\r\n")
        self.assertEqual(parsed["headers"]["code"], 201)
        self.assertEqual(parsed["server"], "nginx")

    def test_http_collects_chunked_headers_and_rejects_oversize(self):
        response = HTTP().receive_response(FakeSocket([b"HTTP/1.1 200 OK\r\n", b"\r\nbody"]), 128)
        self.assertTrue(response.endswith(b"\r\n\r\nbody"))
        with self.assertRaisesRegex(ValueError, "header exceeds"):
            HTTP().receive_response(FakeSocket([b"abcdef"]), 5)

    @patch("plugins.tcp_connect.socket.socket")
    def test_tcp_connect_marks_successful_port_open(self, socket_factory):
        sock = FakeSocket()
        socket_factory.return_value = sock
        context = ScanContext(ScanConfig(timeout=7), Job(JobScope.PORT, "example.test", 443), Result("example.test", 443))
        TCP_Connect().execute(context)
        self.assertEqual(context.result.status, Status.OPEN)
        self.assertEqual(sock.timeout, 7)
        self.assertEqual(sock.address, ("example.test", 443))

    @patch("plugins.tcp_connect.socket.socket")
    def test_tcp_connect_records_refusal(self, socket_factory):
        sock = FakeSocket()
        sock.connect = lambda _address: (_ for _ in ()).throw(ConnectionRefusedError("refused"))
        socket_factory.return_value = sock
        context = ScanContext(ScanConfig(), Job(JobScope.PORT, "example.test", 443), Result("example.test", 443))
        TCP_Connect().execute(context)
        self.assertEqual(context.result.status, Status.CLOSED)
        self.assertIn("refused", context.result.error["tcp"])

    def test_service_detection_prefers_high_confidence_http_evidence(self):
        context = ScanContext(ScanConfig(), Job(JobScope.PORT, "example.test", 80),
                              Result("example.test", 80, plg_data={"http": {"server": "nginx"}}))
        Service_Detection().execute(context)
        self.assertEqual(context.result.plg_data["service"], {"service": "nginx", "confidence": "high"})

    def test_service_detection_uses_common_port_without_evidence(self):
        self.assertEqual(Service_Detection().infer([], 22), [("low", "SSH")])

    def test_revdns_validates_ipv4_and_ipv6_addresses(self):
        plugin = RevDNS()
        self.assertTrue(plugin.valid_ip("2001:db8::1"))
        self.assertFalse(plugin.valid_ip("example.test"))


if __name__ == "__main__":
    unittest.main()
