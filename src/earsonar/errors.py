"""Exception hierarchy. Everything raised by earsonar derives from EarSonarError."""

from __future__ import annotations


class EarSonarError(Exception):
    """Base for every error this package raises."""


# --- configuration ---------------------------------------------------------


class ConfigError(EarSonarError):
    """Config file missing, malformed, or failing validation.

    Always names the offending field path so the user can fix it without guessing.
    """


# --- Sonar / GG ------------------------------------------------------------


class SonarError(EarSonarError):
    """Base for anything wrong with GG or Sonar."""


class CorePropsMissing(SonarError):
    """coreProps.json absent or unreadable -- GG is probably not installed."""


class GGNotRunning(SonarError):
    """The GG control endpoint did not answer."""


class SonarNotReady(SonarError):
    """The sonar sub-app exists but is not enabled/ready/running."""


class SonarUnreachable(SonarError):
    """Sonar's web server did not answer, even after re-discovering the port."""


class SonarModeUnsupported(SonarError):
    """Sonar is not in 'classic' mode, so /classicRedirections does not apply."""


class DeviceNotFound(SonarError):
    """No active physical render device matched the configured name."""


class AmbiguousDevice(SonarError):
    """The configured name matched more than one device."""


class RedirectionFailed(SonarError):
    """A switch was issued but read-back showed it did not fully apply."""


# --- vision ----------------------------------------------------------------


class VisionError(EarSonarError):
    """Base for camera and detection failures."""


class CameraUnavailable(VisionError):
    """The camera could not be opened, or stopped producing frames."""


class ModelNotFound(VisionError):
    """The trained classifier or the face landmarker asset is missing."""


class ModelMismatch(VisionError):
    """The trained model's feature/geometry config disagrees with live config.

    Serving a model whose crops were generated with different geometry produces
    silently wrong predictions, so this is fatal rather than a warning.
    """
