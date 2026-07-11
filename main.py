from src.database import create_database, seed_database
import asyncio
from src.tgbot import start


def main() -> None:
    # create_database()
    # seed_database()

    asyncio.run(start())


if __name__ == "__main__":
    main()
