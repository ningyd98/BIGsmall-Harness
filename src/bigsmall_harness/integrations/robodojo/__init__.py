"""CPU-side RoboDojo RGB/EE integration."""


def __getattr__(name: str) -> type:
    if name == "BigSmallRoboDojoPolicy":
        from .policy import BigSmallRoboDojoPolicy

        return BigSmallRoboDojoPolicy
    raise AttributeError(name)


__all__ = ["BigSmallRoboDojoPolicy"]
