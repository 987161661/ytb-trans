class SourceNotLocalizableError(RuntimeError):
    """The source has no dialogue-bearing transcript to localize."""

    def __init__(self, message: str, *, reason_code: str = "no_dialogue") -> None:
        super().__init__(message)
        self.reason_code = reason_code


class ProductionCampaignCancelled(PermissionError):
    """A running production campaign was cancelled at a stage boundary."""
