from src.database import initialize_database
import asyncio
import sys


def main() -> None:
    initialize_database()

    if "--cli" in sys.argv:
        from src.cli import start_cli

        asyncio.run(start_cli())
    else:
        from src.tgbot import start

        asyncio.run(start())


if __name__ == "__main__":
    main()
