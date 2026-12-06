# haloguard (moved to `halogaurd`)

`haloguard` has moved to **`halogaurd`**.

Please update your dependencies and imports:

```bash
pip install halogaurd
```

```python
from halogaurd import Firewall
```

This package (`haloguard`) is a compatibility shim that forwards imports and the
`haloguard` CLI to `halogaurd` while emitting a `DeprecationWarning`.
