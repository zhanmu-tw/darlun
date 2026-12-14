"""Prompt enhancement — opt-in quality default for terse prompts."""

from darlun.engine.prompt import DEFAULT_SUFFIX, enhance_prompt, is_descriptive


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("DARLUN_PROMPT_ENHANCE", raising=False)
    assert enhance_prompt("a banana") == "a banana"


def test_off_via_explicit_off_values(monkeypatch):
    for v in ("0", "off", "no", "false", "OFF", ""):
        monkeypatch.setenv("DARLUN_PROMPT_ENHANCE", v)
        assert enhance_prompt("a banana") == "a banana"


def test_on_appends_default_suffix(monkeypatch):
    monkeypatch.setenv("DARLUN_PROMPT_ENHANCE", "on")
    assert enhance_prompt("a banana") == f"a banana, {DEFAULT_SUFFIX}"


def test_true_aliases(monkeypatch):
    for v in ("1", "on", "yes", "true", "TRUE"):
        monkeypatch.setenv("DARLUN_PROMPT_ENHANCE", v)
        assert enhance_prompt("a banana") == f"a banana, {DEFAULT_SUFFIX}"


def test_custom_suffix_literal(monkeypatch):
    monkeypatch.setenv("DARLUN_PROMPT_ENHANCE", "studio photo, 8k")
    assert enhance_prompt("a banana") == "a banana, studio photo, 8k"


def test_descriptive_prompt_untouched(monkeypatch):
    monkeypatch.setenv("DARLUN_PROMPT_ENHANCE", "on")
    assert enhance_prompt("a ripe yellow banana on a white background, studio photo") \
        == "a ripe yellow banana on a white background, studio photo"


def test_long_prompt_untouched(monkeypatch):
    monkeypatch.setenv("DARLUN_PROMPT_ENHANCE", "on")
    long_prompt = "a small wooden boat with a red sail on a calm blue lake at sunrise"
    assert enhance_prompt(long_prompt) == long_prompt


def test_keyword_prompt_untouched(monkeypatch):
    monkeypatch.setenv("DARLUN_PROMPT_ENHANCE", "on")
    assert enhance_prompt("professional photograph of a mountain") \
        == "professional photograph of a mountain"


def test_idempotent(monkeypatch):
    monkeypatch.setenv("DARLUN_PROMPT_ENHANCE", "on")
    once = enhance_prompt("a banana")
    twice = enhance_prompt(once)
    assert twice == once


def test_trailing_comma_joins_cleanly(monkeypatch):
    monkeypatch.setenv("DARLUN_PROMPT_ENHANCE", "on")
    assert enhance_prompt("a banana,") == f"a banana, {DEFAULT_SUFFIX}"


def test_empty_and_blank_are_noops(monkeypatch):
    monkeypatch.setenv("DARLUN_PROMPT_ENHANCE", "on")
    assert enhance_prompt("") == ""
    assert enhance_prompt("   ") == "   "


def test_explicit_suffix_overrides_env(monkeypatch):
    monkeypatch.setenv("DARLUN_PROMPT_ENHANCE", "on")
    assert enhance_prompt("a banana", suffix="test suffix") == "a banana, test suffix"
    # suffix="" disables even when env says on
    assert enhance_prompt("a banana", suffix="") == "a banana"


def test_is_descriptive_word_count():
    assert is_descriptive("one two three four five six seven eight")  # 8 words
    assert not is_descriptive("a banana")


def test_is_descriptive_keyword():
    assert is_descriptive("an 8k render of a city")
    assert not is_descriptive("a city")
