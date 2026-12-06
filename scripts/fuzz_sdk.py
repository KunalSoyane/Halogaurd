from haloguard import Firewall

fw = Firewall()

cases = [
    ("None response", lambda: fw.check("p", None)),  # type: ignore[arg-type]
    ("Non-string prompt", lambda: fw.check(123, "resp")),  # type: ignore[arg-type]
    ("Non-string context", lambda: fw.check("p", "resp", context=456)),  # type: ignore[arg-type]
    ("Empty prompt", lambda: fw.check("", "The Eiffel Tower is in Paris.", context="The Eiffel Tower is in Paris.")),
    ("Whitespace-only response", lambda: fw.check("p", "   ", context="context")),
    ("Null bytes in prompt/resp", lambda: fw.check("hello\x00world", "resp\x00test", context="ctx\x00here")),
    ("Huge input >100k chars", lambda: fw.check("p", "r"*100001, context="c")),
    ("Special characters and symbols", lambda: fw.check("!@#$%^&*()_+", "!@#$%^&*()", context="!@#$%^&*()")),
    ("Emoji/Unicode edge cases", lambda: fw.check("\U0001F600"*100, "\U0001F600"*10, context="\U0001F600"*10)),
]

for name, fn in cases:
    try:
        res = fn()
        print(f"{name:<35}: OK -> {res.verdict} (score={res.score:.3f})")
    except Exception as e:
        print(f"{name:<35}: RAISED {type(e).__name__}: {e}")
