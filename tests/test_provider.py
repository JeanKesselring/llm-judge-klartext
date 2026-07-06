import pytest

from klartext_judge.provider import parse_judge_content, parse_judge_response


def test_parse_judge_response() -> None:
    decision = parse_judge_response(
        {
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"verdict":"fail","critique":"Regel 2 verletzt.","failed_rules":["2"]}'
                        )
                    }
                }
            ]
        }
    )

    assert decision.verdict == "fail"
    assert decision.failed_rules == ("2",)


def test_parse_judge_content_rejects_malformed_json() -> None:
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_judge_content("not json")


def test_parse_judge_content_rejects_bad_verdict() -> None:
    with pytest.raises(ValueError, match="verdict"):
        parse_judge_content('{"verdict":"maybe","critique":"x","failed_rules":[]}')
