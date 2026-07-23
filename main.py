from src.database import initialize_database
import asyncio
from src.tgbot import start


def main() -> None:
    initialize_database()

    asyncio.run(start())


if __name__ == "__main__":
    main()
