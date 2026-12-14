from pathlib import Path

from fastapi.templating import Jinja2Templates

ROOT = Path(__file__).resolve().parents[2]


def initials(name: str) -> str:
    return "".join(word[0] for word in name.split()[:2]).upper()


templates = Jinja2Templates(directory=ROOT / "templates")
templates.env.filters["initials"] = initials
