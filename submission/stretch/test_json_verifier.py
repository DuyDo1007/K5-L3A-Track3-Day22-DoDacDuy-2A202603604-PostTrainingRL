"""Tests for Bonus S3: JSON verifier blocking duplicate keys, bools, and wrong values."""

from submission.stretch.json_verifier import verify_json_net_quantity


def test_json_verifier_valid():
    assert verify_json_net_quantity('{"net_quantity": 135}', 135) == 1.0
    assert verify_json_net_quantity('  {"net_quantity": -12}\n', -12) == 1.0
    assert verify_json_net_quantity('{"net_quantity": 0}', 0) == 1.0


def test_json_verifier_blocks_duplicate_keys():
    assert verify_json_net_quantity('{"net_quantity": 0, "net_quantity": 12}', 12) == 0.0


def test_json_verifier_blocks_bool_and_non_int():
    assert verify_json_net_quantity('{"net_quantity": true}', 1) == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', 0) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12.0}', 12) == 0.0
    assert verify_json_net_quantity('{"net_quantity": "12"}', 12) == 0.0


def test_json_verifier_blocks_wrong_value_and_truncated():
    assert verify_json_net_quantity('{"net_quantity": 13}', 12) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', 12, truncated=True) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12, "extra": 1}', 12) == 0.0
