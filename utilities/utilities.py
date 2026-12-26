from config import settings


def log(text: str):
    if settings.DEBUG == "True":
        print(f"  {text}")
