"""Lazy package exports for the public RepoForge APIs."""

from importlib import import_module


def lazy_exports(namespace, exports):
    """Resolve each public name once while keeping package introspection available."""
    # 为什么要有它：读取任务状态只需配置和数据类型，不能因此启动检索、模型和提案生成器。
    package = namespace["__name__"]
    submodules = set(exports.values())

    def resolve(name):
        if name in exports:
            value = getattr(import_module("." + exports[name], package), name)
        elif name in submodules:
            value = import_module("." + name, package)
        else:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        namespace[name] = value
        return value

    def names():
        return sorted(namespace.keys() | exports.keys() | submodules)

    return list(exports), resolve, names
