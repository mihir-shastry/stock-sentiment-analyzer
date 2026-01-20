import os
from dotenv import load_dotenv

# Force reload the .env file
load_dotenv(override=True)

api_key = os.getenv('AI_API')

print(f"--- DEBUGGING KEYS ---")
if api_key is None:
    print("❌ ERROR: AI_API is returning 'None'.")
    print("   -> Python cannot find your .env file.")
    print("   -> Make sure .env is in the SAME folder as this script.")
elif api_key == "":
    print("❌ ERROR: AI_API is empty.")
else:
    # Print the first 5 chars to verify it's loaded
    print(f"✅ Success! Key found: {api_key[:5]}...")