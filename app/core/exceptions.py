class InvalidTokenError(Exception):
    """A JWT is malformed, expired, signed with another key, or of the wrong type."""
