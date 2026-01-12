# utils.py

import os
import subprocess
import sys

# def install_dependencies():
#     """
#     Installs all the required pip packages with specific versions.
#     """
#     print("🚀 Installing required packages...")
#     try:
#         # Using subprocess to run pip commands
#         subprocess.run([sys.executable, "-m", "pip", "install", "tqdm==4.67.1", "--upgrade", "--quiet"], check=True)
#         subprocess.run([sys.executable, "-m", "pip", "install", "openai==2.8.1", "pinecone==7.0.0", "tenacity==8.3.0", "--quiet"], check=True)
#         print("✅ All packages installed successfully.")
#     except subprocess.CalledProcessError as e:
#         print(f"🛑 Error during installation: {e}")

def initialize_clients():
    from openai import OpenAI
    from pinecone import Pinecone, ServerlessSpec
    import os
    from dotenv import load_dotenv 
    """
    Loads API keys from environment variables and initializes OpenAI and Pinecone clients.
    Returns the initialized clients.
    """
    print("\n🔑 Initializing API clients...")
    
    # Load environment variables from .env file
    load_dotenv()
    
    try:
        # Load OpenAI API Key
        api_key = os.getenv("OPENAI_API_KEY")

        # Set environment variable for downstream tools/libraries
        os.environ["OPENAI_API_KEY"] = api_key
        openai_client = OpenAI()
        print("   - OpenAI client initialized.")

        # Load Pinecone API Key and initialize client
        pinecone_api_key = os.getenv('PINECONE_API_KEY')
        pinecone_client = Pinecone(api_key=pinecone_api_key)
        print("   - Pinecone client initialized.")

        print("✅ Clients initialized successfully.")
        return openai_client, pinecone_client

    except Exception as e:
        print(f"An error occurred during client initialization: {e}")
        return None, None
