import os
import argparse
import datetime

class NestedDict(dict):
    """A dictionary that allows attribute-style access to keys."""
    def __init__(self, data=None):
        super().__init__()
        if data is None:
            data = {}
        for key, value in data.items():
            self[key] = self._convert_to_nested_dict(value)
    def _convert_to_nested_dict(self, value):
        if isinstance(value, dict):
            # Warp dictionaries recursively
            return NestedDict(value)
        elif isinstance(value, list):
            return [self._convert_to_nested_dict(item) for item in value]
        return value
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(f"'NestedDict' object has no attribute '{key}'") from e
    def __setattr__(self, key, value):
        self[key] = value
    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError as e:
            raise AttributeError(f"'NestedDict' object has no attribute '{key}'") from e
    def __repr__(self):
        return f"{self.__class__.__name__}({super().__repr__()})"

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected')

def print_colored(message, color="end"):
    colors = {
        # Normal
        "white": "\033[97m",
        "red": "\033[91m",
        "green": "\033[92m",
        "blue": "\033[94m",
        "yellow": "\033[93m",
        "purple": "\033[95m",
        "cyan": "\033[96m",
        # Dark
        "dark_white": "\033[37m",
        "dark_red": "\033[31m",
        "dark_green": "\033[32m",
        "dark_blue": "\033[34m",
        "dark_yellow": "\033[33m",
        "dark_purple": "\033[35m",
        "dark_cyan": "\033[36m",
        # Bright
        "bright_white": "\033[97;1m",
        "bright_red": "\033[91;1m",
        "bright_green": "\033[92;1m",
        "bright_blue": "\033[94;1m",
        "bright_yellow": "\033[93;1m",
        "bright_purple": "\033[95;1m",
        "bright_cyan": "\033[96;1m",
        # End
        "end": "\033[0m",
    }
    print(f"{colors.get(color, colors['end'])}{message}{colors['end']}")

def print_centered_message(message, border_char, total_width, color=None):
    """Print a message centered within a border of a specific character"""

    message_length = len(message)
    padding = (total_width - message_length) // 2
    if padding > 0:
        line = border_char * padding + message + border_char * padding
        # If the total width isn't even, add an extra border character to the right
        if len(line) < total_width:
            line += border_char
    else:
        line = message
    if color is not None:
        print_colored(line, color)
    else:
        print(line)

def print_header(message, border_character, total_width, color=None):
    """Print a message centered within a border of a specific character"""

    # Check message length and total width
    message_length = len(message)
    assert total_width >= message_length, (
        f"Error: total_width ({total_width}) must be greater than or "
        f"equal to the length of the message ({message_length})"
    )
    assert total_width <= 80, f"Error: total_width ({total_width}) is too long (> 80)"

    if color is not None:
        print_colored("=" * total_width, color)
        print_centered_message(message, border_character, total_width, color)
        print_colored("=" * total_width, color)
    else:
        print("=" * total_width)
        print_centered_message(message, "", total_width)
        print("=" * total_width)

def generate_datetime_string():
    """ Generate a unique timestamp string in the format [YYYY_MM_DD_HH_MM_SS] """
    return datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")

def check_and_make_dirs(paths):
    if not isinstance(paths, list):
        paths = [paths]
    for path in paths:
        if not os.path.exists(path):
            os.makedirs(path)