from fastapi import APIRouter

from app.core.languages import LanguageInfo, get_all_languages

router = APIRouter(prefix="/languages", tags=["languages"])


@router.get("", response_model=list[LanguageInfo])
def list_languages() -> list[LanguageInfo]:
    """Return supported source and target languages with provider capabilities."""
    return get_all_languages()
