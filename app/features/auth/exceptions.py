class AccountNotFoundError(Exception):
    pass


class EmailTakenError(Exception):
    pass


class InvalidCredentialsError(Exception):
    pass


class InvalidRefreshTokenError(Exception):
    pass


class NotAuthenticatedError(Exception):
    pass


class OnboardingRequiredError(Exception):
    pass
