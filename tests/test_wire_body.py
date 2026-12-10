"""Actual transport serialization checks; invented HTTP records, no server/model."""
import base64
import copy
import hashlib
import json
import unittest

from competition.ledgerpe_executor.server import _wire_value


def wire(body, *, method="POST"):
    response = b'{"ok": true}'
    return {"method": method, "path": "/tokenize", "request_body_base64": base64.b64encode(body).decode(),
            "request_bytes": len(body), "request_sha256": hashlib.sha256(body).hexdigest(), "http_status": 200,
            "body_base64": base64.b64encode(response).decode(), "body_bytes": len(response),
            "body_sha256": hashlib.sha256(response).hexdigest(), "complete": True, "error_type": None,
            "content_length_header": str(len(response)), "declared_content_length": len(response),
            "response_chunked": False, "response_length_before_read": len(response), "response_length_after_read": 0}


class WireBodyTests(unittest.TestCase):
    def test_actual_spaced_and_compact_transport_bytes_are_both_verified(self):
        payload = {"model": "invented", "messages": [{"role": "user", "content": "fixture"}], "flag": True}
        spaced = json.dumps(payload, allow_nan=False).encode()
        compact = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        self.assertNotEqual(spaced, compact)
        for body in (spaced, compact):
            with self.subTest(body=body):
                self.assertEqual(_wire_value(wire(body), "/tokenize", payload), {"ok": True})

    def test_changed_body_even_with_its_correct_hash_rejected(self):
        with self.assertRaisesRegex(ValueError, "request JSON differs"):
            _wire_value(wire(b'{"model":"changed"}'), "/tokenize", {"model": "expected"})

    def test_forged_hash_or_byte_count_rejected(self):
        actual = wire(b'{"model":"invented"}')
        for field, value in (("request_sha256", "0" * 64), ("request_bytes", 1)):
            changed = copy.deepcopy(actual)
            changed[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "request differs"):
                _wire_value(changed, "/tokenize", {"model": "invented"})

    def test_invalid_encoding_and_duplicate_json_fields_rejected(self):
        changed = wire(b'{}')
        changed["request_body_base64"] = "%%%"
        with self.assertRaisesRegex(ValueError, "Invalid frontend request encoding"):
            _wire_value(changed, "/tokenize", {})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            _wire_value(wire(b'{"x":1,"x":1}'), "/tokenize", {"x": 1})

    def test_get_requires_empty_body(self):
        self.assertEqual(_wire_value(wire(b'', method="GET"), "/tokenize", None), {"ok": True})
        with self.assertRaisesRegex(ValueError, "request JSON differs"):
            _wire_value(wire(b'{}', method="GET"), "/tokenize", None)


if __name__ == "__main__":
    unittest.main()
