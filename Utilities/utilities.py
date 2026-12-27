from config import settings


def log(text: str):
    if settings.DEBUG == "True":
        print(f"  \033[90m{text}\033[0m")
