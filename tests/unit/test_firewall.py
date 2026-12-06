from __future__ import annotations

import pytest

from halogaurd import ConfigError, Firewall, InputTooLargeError


def test_input_too_large() -> None:
    fw = Firewall(max_input_chars=10)
    with pytest.raises(InputTooLargeError):
        fw.check("p", "r" * 11, context="c")


def test_non_string_input() -> None:
    fw = Firewall()
    with pytest.raises(ConfigError):
        fw.check("p", 123, context="c")  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        fw.check("p", None, context="c")  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        fw.check(None, "r", context="c")  # type: ignore[arg-type]


def test_empty_string_context_fallback_and_strict_context() -> None:
    # Default (mode="auto"): strict_context=False falls back to consistency mode with warning
    fw = Firewall()
    with pytest.warns(UserWarning, match="empty context provided"):
        res = fw.check("p", "The sky is blue. The grass is green.", context="")
    assert res.mode_used == "consistency"
    assert "fell back to consistency mode" in res.reason

    with pytest.warns(UserWarning, match="empty context provided"):
        res_spaces = fw.check("p", "The sky is blue. The grass is green.", context="   ")
    assert res_spaces.mode_used == "consistency"

    # When strict_context=True in mode="auto": raises ConfigError
    fw_strict = Firewall(strict_context=True)
    with pytest.raises(ConfigError):
        fw_strict.check("p", "r", context="")
    with pytest.raises(ConfigError):
        fw_strict.check("p", "r", context="   ")


def test_entailment_mode_empty_context_always_raises() -> None:
    # Explicit mode="entailment" requires non-empty context and always raises ConfigError
    fw_entail = Firewall(mode="entailment")
    with pytest.raises(ConfigError, match="entailment mode requires non-empty context"):
        fw_entail.check("p", "r", context="")
    with pytest.raises(ConfigError, match="entailment mode requires non-empty context"):
        fw_entail.check("p", "r", context="   ")
    with pytest.raises(ConfigError, match="entailment mode requires non-empty context"):
        fw_entail.check("p", "r", context=None)
    with pytest.raises(ConfigError, match="entailment mode requires non-empty context"):
        fw_entail.check("p", "r")

    # strict_context=True also raises ConfigError
    fw_strict_entail = Firewall(mode="entailment", strict_context=True)
    with pytest.raises(ConfigError):
        fw_strict_entail.check("p", "r", context="")
    with pytest.raises(ConfigError):
        fw_strict_entail.check("p", "r", context=None)

