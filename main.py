from src.agent1_user_communication import test_chat
from src.database import create_database, seed_database
from src.vector_store import load_docs_and_get_retriever

def main():
    create_database()
    seed_database
    print("Hello from parking-chatbot!")
    test_chat()


if __name__ == "__main__":
    main()
