from typing import Annotated

from pydantic import AfterValidator, BaseModel, BeforeValidator, EmailStr, StringConstraints

BCRYPT_MAX_BYTES = 72


def normalize_email(value: str) -> str:
    return value.strip().lower()


def fits_bcrypt(password: str) -> str:
    if len(password.encode()) > BCRYPT_MAX_BYTES:
        raise ValueError("Пароль задовгий")
    return password


Email = Annotated[EmailStr, BeforeValidator(normalize_email)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=50)]
Password = Annotated[str, AfterValidator(fits_bcrypt)]
NewPassword = Annotated[Password, StringConstraints(min_length=8)]


class RegisterForm(BaseModel):
    name: Name
    email: Email
    password: NewPassword


class LoginForm(BaseModel):
    email: Email
    password: Password
