class DynamicConfig:
    """
    A class to dynamically create instances of a given class with specified arguments.

    Usage:

    custom_cfg = DynamicConfig(CustomClass, arg1=value1, arg2=value2, ...)
    instance = custom_cfg.build()

    # When you want to add or remove arguments:
    custom_cfg.arg3 = value3   # Add an argument
    custom_cfg.remove('arg2')  # Remove an argument
    print(custom_cfg)          # You can print the current configuration
    instance_new = custom_cfg.build()  # Build a new instance with the updated arguments
    """
    def __init__(self, cls: type, **kwargs):
        self.cls = cls
        for k, v in kwargs.items():
            setattr(self, k, v)

    def arguments(self):
        """Return the keyword arguments without constructing the object."""
        return {
            k: v for k, v in self.__dict__.items()
            if not k.startswith('_') and k != "cls"
        }

    def build(self):
        """Build an instance of the configured class."""
        return self.cls(**self.arguments())

    def add(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def remove(self, key: str) -> None:
        """
        Remove an attribute from the instance.
        :param key: The name of the attribute to remove.
        :return: None
        """
        if hasattr(self, key):
            delattr(self, key)


    def __str__(self):
        lines = [f"-- {self.cls.__name__} Config --"]
        for k, v in self.__dict__.items():
            if not k.startswith('_') and k != "cls":
                lines.append(f"{k}: {v}")
        return "\n".join(lines)


    def __repr__(self):
        return self.__str__()
