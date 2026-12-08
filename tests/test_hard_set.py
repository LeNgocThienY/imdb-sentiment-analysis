from data import load_hard_set


def test_hard_set_is_well_formed():
    hard = load_hard_set()
    assert len(hard) == 50
    assert set(hard["label"]) == {0, 1}
    assert set(hard["category"]) == {"negation", "sarcasm", "contrast", "plain"}
    assert not hard["text"].duplicated().any()
