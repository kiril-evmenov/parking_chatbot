from src.database import create_database, seed_database
import asyncio
from src.tgbot import start

if __name__ == "__main__":
    # create_database()
    # seed_database()

    asyncio.run(start())
