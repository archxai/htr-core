class HTRCoreError(Exception):
    """Base exception for all htr_core errors."""
    pass

class HTRInferenceError(HTRCoreError):
    """Raised when AI model inference fails."""
    pass

class HTRDatabaseError(HTRCoreError):
    """Raised when a database operation fails."""
    pass