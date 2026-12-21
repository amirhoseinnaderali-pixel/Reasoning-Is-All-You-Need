from cttr_vps.evaluation import matches_output


def test_explicit_empty_answer_requires_successful_execution():
    test = {"expected_output": ""}
    result = {"success": True, "output": ""}
    assert matches_output(result, test)
    assert not matches_output(result, {})
    assert not matches_output(dict(result, success=False), test)
    assert not matches_output(dict(result, timeout=True), test)
    assert not matches_output({"success": True}, test)


def test_zero_is_a_valid_expected_output():
    result = {"success": True, "output": "0\n"}
    assert matches_output(result, {"expected_output": 0})
    assert not matches_output(result, {"expected_output": 1})
