from run import parser


def test_predict_accepts_explicit_empty_text():
    args = parser().parse_args(["predict", "--config", "x.yaml", "--checkpoint", "x.pt", "--text"])
    assert args.text == ""


def test_llm_validate_accepts_response_file():
    args = parser().parse_args(["llm-validate", "--text", "甲", "--response-file", "result.json"])
    assert args.response_file == "result.json" and args.response is None
