import importlib._bootstrap as bootstrap
import time
import types
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock, get_ident
from typing import Any, Callable, ClassVar, Type

#: Stand-in constant in the trampoline body, swapped for the graft target. Must be
#: a value the compiler stores in `co_consts`; see `graft_function_code`.
_PLACEHOLDER = "__graft_target__"


def graft_function_code(
    func_obj: types.FunctionType, target_func: Callable[..., Any]
) -> types.FunctionType:
    """
    Graft new behavior into an existing function object by replacing its bytecode.

    This performs a low-level "code graft": it replaces the __code__ of `func_obj` with a
    trampoline that forwards all calls to `target_func`. This preserves the identity of
    `func_obj`, so any existing references to it (e.g., in closures, default arguments,
    or module-level globals) will now invoke `target_func` without reassignment.

    The original function body is preserved and returned as a new callable, reconstructed
    using the original code object and global context. This allows the caller to still
    invoke the original logic after the graft.

    Parameters:
        func_obj (function): The live function object to graft into.
        target_func (function): The replacement logic to route calls to.

    Returns:
        function: A clone of the original `func_obj` before the code graft.
    """
    trampoline = getattr(graft_function_code, "_trampoline", None)
    if trampoline is None:
        ns: dict[str, Any] = {}
        with warnings.catch_warnings():
            # Silence "SyntaxWarning: 'str' object is not callable; perhaps you missed a comma?""
            warnings.simplefilter("ignore", SyntaxWarning)
            # This uses an obscure but clever bytecode-level hack that lets you redirect
            # calls by swapping out the `co_consts` of a function object.
            #
            # The placeholder must be a value the compiler is forced to store in
            # `co_consts`. A small integer is not: since 3.14 CPython compiles it to
            # `LOAD_SMALL_INT`, which encodes the value directly in the instruction and
            # never consults `co_consts`, so replacing the constant has no effect and the
            # call fails with "'int' object is not callable". A string is always loaded
            # through `LOAD_CONST`.
            exec(
                f"def _trampoline(*args, **kwargs): return {_PLACEHOLDER!r}(*args, **kwargs)",
                ns,
            )
        trampoline = graft_function_code._trampoline = ns["_trampoline"]  # type: ignore
        assert _PLACEHOLDER in trampoline.__code__.co_consts
    # Replace the placeholder constant with our target function. Its index moved
    # between releases -- 3.13 and earlier store the implicit return-None first --
    # so find it rather than assuming a position.
    consts = trampoline.__code__.co_consts
    slot = consts.index(_PLACEHOLDER)
    new_code = trampoline.__code__.replace(
        co_consts=consts[:slot] + (target_func,) + consts[slot + 1 :]
    )
    # Graft the new target function into func_obj by replacing its __code__
    func_code, func_obj.__code__ = func_obj.__code__, new_code
    # Reconstruct new callable with the original function body
    new_func = types.FunctionType(
        func_code,
        func_obj.__globals__,
        name=func_obj.__name__,
        argdefs=func_obj.__defaults__,
        closure=func_obj.__closure__,
    )
    return new_func


###


class NA:
    pass


@dataclass(slots=True)
class Module:
    """
    Represents a Python module with its loading and execution metrics.

    Attributes:
        idx (int): Unique index of the module.
        name (str): Name of the module.

        parent (Module | None): Parent module, if any.
        children (list[Module]): List of child modules.

        failed (bool): Whether the module loading failed.

        total_ms (float): Total time taken for the module to import, excluding children.
        create_ms (float): Time taken to create the module (for extensions).
        load_ms (float | None): Time taken to load the module from disk.
        compile_ms (float | None): Time taken to compile the module (if applicable).
        exec_ms (float): Time taken to execute the body of the module.
    """

    # Modules in Python are loaded in a tree-like structure: each module may load other modules,
    # forming a parent-child hierarchy. This profiler captures that structure and tracks timing
    # for each major phase of a module's import.
    #
    # The `idx` field is a global sequence number used to preserve the order in which modules
    # were imported, even across threads. Parent-child relationships are preserved via the
    # `parent` and `children` fields.
    #
    # The import sequence begins with `_load_unlocked()`, which calls `module_from_spec()`.
    # This in turn calls the loader's `create_module()`, followed by `exec_module()`.
    # We record the durations of these calls in `_create_module_duration` and `_exec_module_duration`.
    #
    # Additionally, we instrument the loader's `get_code()` and `source_to_code()` methods
    # to measure time spent loading and compiling source code, if applicable. These are optional:
    # not all loaders use them, and they're only relevant for source-based imports.
    #
    # It's important to note: `exec_module()` typically calls `get_code()`, which may call
    # `source_to_code()` internally. Thus, both `_get_code_duration` and `_source_to_code_duration`
    # are nested within `_exec_module_duration` (`exec_module()` → `get_code` → `source_to_code`).

    idx: int
    name: str

    parent: "Module | None" = field(default=None, repr=False)
    children: list["Module"] = field(default_factory=list, repr=False)

    #: True when the module was imported before :meth:`ImportsMonitor.mark_boundary`
    #: was called -- that is, during startup rather than lazily afterwards. A
    #: caller that never marks a boundary sees every module as startup.
    startup: bool = True

    failed: bool = False

    _create_module_duration: float = field(default=0.0, repr=False)
    _exec_module_duration: float = field(default=0.0, repr=False)
    _get_code_duration: float | None = field(default=None, repr=False)
    _source_to_code_duration: float | None = field(default=None, repr=False)

    _cached_excl_time: float | Type[NA] = field(default=NA, repr=False)
    _cached_total_ms: float | Type[NA] = field(default=NA, repr=False)
    _cached_create_ms: float | Type[NA] = field(default=NA, repr=False)
    _cached_load_ms: float | Type[NA] | None = field(default=NA, repr=False)
    _cached_compile_ms: float | Type[NA] | None = field(default=NA, repr=False)
    _cached_exec_ms: float | Type[NA] = field(default=NA, repr=False)
    # Set by `exec_ms` when the phase arithmetic underflows.
    _phase_underflow: bool = field(default=False, repr=False)

    @property
    def _excl_time(self) -> float:
        if self._cached_excl_time is NA:
            children_total = sum(
                c._create_module_duration + c._exec_module_duration
                for c in self.children
            )
            self._cached_excl_time = self._exec_module_duration - children_total
        return self._cached_excl_time  # type: ignore

    @property
    def total_ms(self) -> float:
        if self._cached_total_ms is NA:
            self._cached_total_ms = (
                self._create_module_duration + self._excl_time
            ) * 1000
        return self._cached_total_ms  # type: ignore

    @property
    def create_ms(self) -> float:
        if self._cached_create_ms is NA:
            self._cached_create_ms = self._create_module_duration * 1000
        return self._cached_create_ms  # type: ignore

    @property
    def load_ms(self) -> float | None:
        if self._cached_load_ms is NA:
            load_time = self._get_code_duration
            if load_time is not None:
                _source_to_code_duration = self._source_to_code_duration
                if _source_to_code_duration is not None:
                    load_time -= _source_to_code_duration
                load_time *= 1000
            self._cached_load_ms = load_time
        return self._cached_load_ms  # type: ignore

    @property
    def compile_ms(self) -> float | None:
        if self._cached_compile_ms is NA:
            compile_time = self._source_to_code_duration
            if compile_time is not None:
                compile_time *= 1000
            self._cached_compile_ms = compile_time
        return self._cached_compile_ms  # type: ignore

    @property
    def exec_ms(self) -> float:
        if self._cached_exec_ms is NA:
            exec_time = self._excl_time
            _get_code_duration = self._get_code_duration
            if _get_code_duration is not None:
                exec_time -= _get_code_duration
            # Nested durations are measured independently, so they can still
            # sum to slightly more than the window containing them. A negative
            # duration is worse than a zero, and clamping silently is worse
            # than both.
            if exec_time < 0.0:
                self._phase_underflow = True
                exec_time = 0.0
            self._cached_exec_ms = exec_time * 1000
        return self._cached_exec_ms  # type: ignore


@dataclass
class ThreadState:
    modules: list[Module] = field(default_factory=list)
    stack: list[Module] = field(default_factory=list)
    idx: int = 0


class ImportsMonitor:
    _registry: ClassVar[dict[int, ThreadState]] = {}
    _lock: ClassVar[Lock] = Lock()
    _original_find_spec_func: ClassVar[Callable[..., Any] | None] = None
    _instrumented_loaders: ClassVar[dict[type, dict[str, Callable[..., Any]]]] = {}
    _past_boundary: ClassVar[bool] = False
    _install_count: ClassVar[int] = 0

    @classmethod
    def mark_boundary(cls) -> None:
        """Declare that startup is over.

        Everything imported from here on is recorded with ``startup=False``. An
        import before the boundary is startup cost; one after it is lazy-loading
        behaviour, and conflating them makes both unreadable.

        Idempotent, and safe to never call: without it every module is startup.
        """
        cls._past_boundary = True

    @classmethod
    def _get_thread_data(cls) -> ThreadState:
        tid = get_ident()
        with cls._lock:
            if tid not in cls._registry:
                cls._registry[tid] = ThreadState()
            return cls._registry[tid]

    @classmethod
    def _instrument_loader_class(cls, loader_class: type[Any]) -> None:
        loader: dict[str, Callable[..., Any]] = {}
        cls._instrumented_loaders[loader_class] = loader

        # Instrument create_module, which is called when a module is created
        # from a spec. This is typically used for extension modules.

        def create_module(*args: Any, **kwargs: Any) -> Any:
            td = cls._get_thread_data()
            # A native module's initialisation can import other modules:
            # `PyInit__decimal` imports `numbers`. Those complete before this
            # module has a record of its own, so they are attached to whatever
            # is on the stack -- the *grandparent* -- while their time is also
            # inside the duration measured here. Left alone that double-counts
            # them, and the grandparent's `exec_ms` goes negative.
            top = td.stack[-1] if td.stack else None
            mark = len(td.modules)
            start = time.perf_counter()
            try:
                module = orig_create_module(*args, **kwargs)
            finally:
                duration = time.perf_counter() - start
                if top is not None:
                    duration -= sum(
                        nested._create_module_duration + nested._exec_module_duration
                        for nested in td.modules[mark:]
                        if nested.parent is top
                    )
            spec = args[-1]  # we assume the last argument is the spec object
            assert isinstance(spec, bootstrap.ModuleSpec)
            spec._create_module_duration = duration  # type: ignore
            return module

        orig_create_module = loader_class.create_module
        loader["create_module"] = orig_create_module
        loader_class.create_module = create_module

        # Instrument exec_module, which is called to execute the module's code.

        def exec_module(*args: Any, **kwargs: Any) -> Any:
            module = args[-1]  # we assume the last argument is the module object
            assert isinstance(module, types.ModuleType)
            td = cls._get_thread_data()
            parent = td.stack[-1] if td.stack else None
            td.idx += 1
            # The spec name, not `module.__name__`: an extension module is free
            # to report a different name, and some do. On CPython 3.12
            # `_decimal.__name__` is `"decimal"`, so keying on `__name__` makes
            # `decimal` appear as its own child. Fixed upstream in 3.14; the
            # spec name is correct on every version.
            spec_obj = getattr(module, '__spec__', None)
            m = Module(
                idx=td.idx,
                name=getattr(spec_obj, 'name', None) or module.__name__,
                parent=parent,
                startup=not cls._past_boundary,
            )
            if hasattr(module.__spec__, "_create_module_duration"):
                m._create_module_duration = module.__spec__._create_module_duration  # type: ignore
            if parent:
                parent.children.append(m)
            td.stack.append(m)
            start = time.perf_counter()
            try:
                return orig_exec_module(*args, **kwargs)
            except:
                m.failed = True
                raise
            finally:
                duration = time.perf_counter() - start
                m._exec_module_duration = duration
                td.stack.pop()
                td.modules.append(m)

        orig_exec_module = loader_class.exec_module
        loader["exec_module"] = orig_exec_module
        loader_class.exec_module = exec_module

        # Instrument get_code, which is called to retrieve the module's code.
        # Like source_to_code below, this is optional: a loader is free not to
        # define it, and wrapper loaders in particular may forward attributes from
        # instances rather than exposing them on the class.

        if hasattr(loader_class, "get_code"):

            def get_code(*args: Any, **kwargs: Any) -> Any:
                start = time.perf_counter()
                try:
                    return orig_get_code(*args, **kwargs)
                finally:
                    duration = time.perf_counter() - start
                    td = cls._get_thread_data()
                    if td.stack:
                        td.stack[-1]._get_code_duration = duration

            orig_get_code = loader_class.get_code
            loader["get_code"] = orig_get_code
            loader_class.get_code = get_code

        # Instrument source_to_code, which is called to compile source code to bytecode.
        # This is typically only used (and only exists) for source-based modules (e.g., .py files).

        if hasattr(loader_class, "source_to_code"):

            def source_to_code(*args: Any, **kwargs: Any) -> Any:
                start = time.perf_counter()
                try:
                    return orig_source_to_code(*args, **kwargs)
                finally:
                    duration = time.perf_counter() - start
                    td = cls._get_thread_data()
                    if td.stack:
                        td.stack[-1]._source_to_code_duration = duration

            orig_source_to_code = loader_class.source_to_code
            loader["source_to_code"] = orig_source_to_code
            loader_class.source_to_code = source_to_code

    @classmethod
    def install(cls) -> None:
        if cls._install_count == 0:

            def _find_spec(*args: Any, **kwargs: Any) -> Any:
                spec = _original_find_spec(*args, **kwargs)
                if spec is not None:
                    loader_class = spec.loader
                    if not isinstance(loader_class, type):
                        loader_class = type(loader_class)
                    if loader_class not in cls._instrumented_loaders:
                        cls._instrument_loader_class(loader_class)
                return spec

            _original_find_spec = graft_function_code(
                bootstrap._find_spec,  # type: ignore
                _find_spec,
            )
            cls._original_find_spec_func = _original_find_spec
        cls._install_count += 1

    @classmethod
    def uninstall(cls) -> None:
        if cls._install_count == 0:
            return

        cls._install_count -= 1

        if cls._install_count == 0:
            _original_find_spec = cls._original_find_spec_func
            if _original_find_spec is not None:
                bootstrap._find_spec.__code__ = _original_find_spec.__code__  # type: ignore

            for loader_cls, methods in cls._instrumented_loaders.items():
                for method_name, original_func in methods.items():
                    setattr(loader_cls, method_name, original_func)

            cls._instrumented_loaders.clear()
            cls._original_find_spec_func = None
            # A fresh install starts before its own boundary, otherwise the
            # second `active()` block in a process records everything as
            # deferred because the first one marked the boundary.
            cls._past_boundary = False

    @classmethod
    @contextmanager
    def active(cls) -> Iterator[None]:
        cls.install()
        try:
            yield
        finally:
            cls.uninstall()

    @classmethod
    def pop_collect_modules(cls) -> list[Module]:
        with cls._lock:
            old_data, cls._registry = cls._registry, {}

        modules = []
        for state in old_data.values():
            modules.extend(state.modules)
        return modules

    @classmethod
    def print_modules(cls) -> None:
        modules = cls.pop_collect_modules()
        _print_tree(modules)


###


def _print_line(
    label: str = "",
    total_label: str = "",
    create_label: str = "",
    load_label: str = "",
    compile_label: str = "",
    exec_label: str = "",
) -> None:
    print(
        f"{total_label:>10} {create_label:>10} {load_label:>10} {compile_label:>10} {exec_label:>10} │ {label}"
    )


def _ms_to_label(ms: float | None) -> str:
    if ms is None:
        return "-"
    return f"{ms:6.2f} ms"


def _print_tree(modules: list[Module]) -> None:
    _print_line("Module", "Total", "Creation", "Load", "Compile", "Exec")

    roots = [m for m in modules if m.parent is None]
    for root in sorted(roots, key=lambda m: m.idx):
        _print_node(root)

    total_label = _ms_to_label(sum(m.total_ms or 0 for m in modules))
    create_label = _ms_to_label(sum(m.create_ms or 0 for m in modules))
    load_label = _ms_to_label(sum(m.load_ms or 0 for m in modules))
    compile_label = _ms_to_label(sum(m.compile_ms or 0 for m in modules))
    exec_label = _ms_to_label(sum(m.exec_ms or 0 for m in modules))

    _print_line("", total_label, create_label, load_label, compile_label, exec_label)


def _print_node(m: Module, indent: int = 0) -> None:
    label = ""
    label += "﹒" * indent
    label += m.name
    label += " "
    label += "✘" if m.failed else "✓"

    total_label = _ms_to_label(m.total_ms)
    create_label = _ms_to_label(m.create_ms)
    load_label = _ms_to_label(m.load_ms)
    compile_label = _ms_to_label(m.compile_ms)
    exec_label = _ms_to_label(m.exec_ms)

    _print_line(label, total_label, create_label, load_label, compile_label, exec_label)

    for c in sorted(m.children, key=lambda c: c.idx):
        _print_node(c, indent + 1)


###

if __name__ == "__main__":
    with ImportsMonitor.active():
        # trigger imports for the example to print something
        import http.server
        import json
        import urllib

    ImportsMonitor.print_modules()
