"""Auto-discovery registry for self-contained drop-in modules under ``modules/``."""

from __future__ import annotations

import importlib.util
import inspect
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from app.core.paths import get_modules_dir
from app.engine.contracts import BaseModule

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModuleLoadWarning:
    """Non-fatal diagnostic captured when a module folder fails to load."""

    module_path: Path
    reason: str


class ModuleRegistry:
    """Scans ``modules/<category>/<module_id>/`` safely without crashing core."""

    def __init__(self, modules_root: Path | None = None) -> None:
        self.modules_root = (
            Path(modules_root) if modules_root is not None else get_modules_dir()
        )
        self._modules_by_id: dict[str, type[BaseModule]] = {}
        self._module_dirs_by_id: dict[str, Path] = {}
        self.warnings: list[ModuleLoadWarning] = []

    def discover(self) -> None:
        """Scan ``modules_root`` and register every valid ``BaseModule`` subclass."""
        self._modules_by_id.clear()
        self._module_dirs_by_id.clear()
        self.warnings.clear()

        if not self.modules_root.is_dir():
            logger.info("Modules directory does not exist yet: %s", self.modules_root)
            return

        # Expect two-level structure: modules/<category>/<module_id>/__init__.py.
        for category_dir in sorted(self.modules_root.iterdir()):
            if not category_dir.is_dir() or category_dir.name.startswith((".", "_")):
                continue
            for module_dir in sorted(category_dir.iterdir()):
                if not module_dir.is_dir() or module_dir.name.startswith((".", "_")):
                    continue
                init_file = module_dir / "__init__.py"
                if not init_file.is_file():
                    continue
                self._load_module_folder(category_dir.name, module_dir, init_file)

    def _load_module_folder(
        self, category_name: str, module_dir: Path, init_file: Path
    ) -> None:
        """Import one module package inside an error boundary and validate it."""
        synthetic_package = f"visomaster_module_{category_name}_{module_dir.name}"
        try:
            spec = importlib.util.spec_from_file_location(
                synthetic_package,
                init_file,
                submodule_search_locations=[str(module_dir)],
            )
            if spec is None or spec.loader is None:
                self._record_warning(module_dir, "Could not build Python module spec.")
                return

            loaded_pkg = importlib.util.module_from_spec(spec)
            sys.modules[synthetic_package] = loaded_pkg
            spec.loader.exec_module(loaded_pkg)

            module_cls = getattr(loaded_pkg, "MODULE_CLASS", None)
            if (
                module_cls is None
                or not inspect.isclass(module_cls)
                or not issubclass(module_cls, BaseModule)
                or inspect.isabstract(module_cls)
            ):
                self._record_warning(
                    module_dir,
                    "__init__.py must export a concrete BaseModule subclass as MODULE_CLASS.",
                )
                return

            module_id = module_cls.spec.id
            if module_id in self._modules_by_id:
                self._record_warning(
                    module_dir,
                    f"Duplicate module spec.id '{module_id}'; skipping.",
                )
                return

            self._modules_by_id[module_id] = module_cls
            self._module_dirs_by_id[module_id] = module_dir
        except Exception as exc:
            self._record_warning(module_dir, f"{type(exc).__name__}: {exc}")

    def _record_warning(self, module_dir: Path, reason: str) -> None:
        """Record a non-fatal load failure so broken modules never crash startup."""
        logger.warning("Skipping module at %s: %s", module_dir, reason)
        self.warnings.append(ModuleLoadWarning(module_path=module_dir, reason=reason))

    def list_modules(self, scope: str | None = None) -> list[type[BaseModule]]:
        """Return discovered module classes, optionally filtered by ``scope``."""
        modules = list(self._modules_by_id.values())
        if scope is not None:
            modules = [
                module_cls for module_cls in modules if module_cls.spec.scope == scope
            ]
        return sorted(modules, key=lambda cls: (cls.spec.category, cls.spec.name))

    def list_by_category(
        self, scope: str | None = None
    ) -> dict[str, list[type[BaseModule]]]:
        """Group discovered modules by ``ModuleSpec.category`` for dropdown menus."""
        grouped: dict[str, list[type[BaseModule]]] = {}
        for module_cls in self.list_modules(scope=scope):
            grouped.setdefault(module_cls.spec.category, []).append(module_cls)
        return grouped

    def get_module_class(self, module_id: str) -> type[BaseModule] | None:
        """Look up a discovered ``BaseModule`` subclass by its stable ``spec.id``."""
        return self._modules_by_id.get(module_id)

    def get_module_dir(self, module_id: str) -> Path | None:
        """Return the filesystem directory of a discovered module (for custom widgets)."""
        return self._module_dirs_by_id.get(module_id)
