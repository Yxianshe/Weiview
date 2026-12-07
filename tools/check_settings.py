"""Keep automated Qt checks separate from the user's normal preferences."""
from pathlib import Path


def isolate_preferences(directory):
    from PyQt5 import QtCore
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    original = getattr(QtCore.QSettings, '_original_settings', QtCore.QSettings)

    class IsolatedSettings(original):
        _original_settings = original

        def __init__(self, *args, **kwargs):
            # Application checks use the organization/application constructor.
            # Explicit file constructors retain their test-specific destination.
            if len(args) == 2 and all(isinstance(value, str) for value in args):
                super().__init__(str(directory / f'{args[0]}-{args[1]}.ini'), original.IniFormat)
            else:
                super().__init__(*args, **kwargs)

    QtCore.QSettings = IsolatedSettings
    return directory
