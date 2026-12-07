"""Generic string-name -> factory registries for swappable components.

Every swappable axis of the benchmark (model, noise scheme, input/target
preprocessing, loss, lightning module) has its own registry. A component is
registered by name with a decorator, and resolved by name at run time from a
config value. Adding a new component is therefore *one new file* under
``ulbench/plugins/`` that calls ``@SOME_REGISTRY.register("my_name")`` -- no
edits to the harness core or to the read-only reference code.

The factory signature is uniform: ``factory(cfg: dict) -> object``. The kind of
object differs per registry (see the named instances at the bottom).
"""

from __future__ import annotations

from typing import Callable, Dict, Generic, List, Optional, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """A named map from string keys to factory callables.

    Keys are normalized (stripped + lowercased) so the CSV is forgiving about
    case / whitespace.
    """

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._factories: Dict[str, Callable[..., T]] = {}

    @staticmethod
    def _key(name: str) -> str:
        return str(name).strip().lower()

    def register(
        self,
        name: str,
        fn: Optional[Callable[..., T]] = None,
        *,
        aliases: Optional[List[str]] = None,
    ):
        """Register ``fn`` under ``name`` (+ optional aliases).

        Usable as a decorator::

            @MODEL_REGISTRY.register("unet_smp", aliases=["default"])
            def build(cfg): ...

        or directly: ``MODEL_REGISTRY.register("unet_smp", build)``.
        """
        names = [name] + list(aliases or [])

        def _deco(f: Callable[..., T]) -> Callable[..., T]:
            for n in names:
                key = self._key(n)
                if key in self._factories and self._factories[key] is not f:
                    raise KeyError(
                        f"{self.kind} factory '{key}' already registered "
                        f"(have {sorted(self._factories)})"
                    )
                self._factories[key] = f
            return f

        return _deco if fn is None else _deco(fn)

    def create(self, name: str, *args, **kwargs) -> T:
        key = self._key(name)
        if key not in self._factories:
            raise KeyError(
                f"unknown {self.kind} '{name}'. available: {self.available()}"
            )
        return self._factories[key](*args, **kwargs)

    def has(self, name: str) -> bool:
        return self._key(name) in self._factories

    def available(self) -> List[str]:
        return sorted(self._factories)


# ---------------------------------------------------------------------------
# The swappable axes. Factory contract for each:
#   MODEL_REGISTRY     : cfg -> torch.nn.Module
#   NOISE_REGISTRY     : cfg -> NoiseModel  (see ulbench.dataset for protocol)
#   INPUT_TF_REGISTRY  : cfg -> Callable[[np.ndarray], np.ndarray]   (input transform)
#   TARGET_TF_REGISTRY : cfg -> Callable[[np.ndarray], np.ndarray]   (target transform)
#   LOSS_REGISTRY      : cfg -> torch.nn.Module
#   LITMODULE_REGISTRY : cfg -> pytorch_lightning.LightningModule
# ---------------------------------------------------------------------------
MODEL_REGISTRY: "Registry" = Registry("model")
NOISE_REGISTRY: "Registry" = Registry("noise")
INPUT_TF_REGISTRY: "Registry" = Registry("input_transform")
TARGET_TF_REGISTRY: "Registry" = Registry("target_transform")
LOSS_REGISTRY: "Registry" = Registry("loss")
LITMODULE_REGISTRY: "Registry" = Registry("litmodule")

# Map config-key -> registry, used by config validation and component resolution.
REGISTRY_FOR_KEY: Dict[str, Registry] = {
    "model": MODEL_REGISTRY,
    "noise_model": NOISE_REGISTRY,
    "input_transform": INPUT_TF_REGISTRY,
    "target_transform": TARGET_TF_REGISTRY,
    "loss": LOSS_REGISTRY,
    "litmodule": LITMODULE_REGISTRY,
}


def load_plugins() -> None:
    """Import every plugin module so its @register decorators run.

    Safe to call repeatedly. Importing ``ulbench.plugins`` triggers the
    auto-discovery in ``plugins/__init__.py``.
    """
    import ulbench.plugins  # noqa: F401  (import side-effect = registration)
