"""
Gemini API Connection Test Script
Project: AI-Based Plant Leaf Disease Detection and Analysis Using Google Gemini API

Requirements:
- Loads API key securely from .env using python-dotenv.
- Validates the key before making any requests.
- Uses official Google Gen AI Python SDK (google-genai).
- Uses a supported Gemini Flash model (gemini-2.5-flash) suitable for image understanding.
- Safely handles errors (auth, quota, network) without exposing the secret key.
"""

import os
import sys
from dotenv import load_dotenv
from google import genai
from google.genai import errors


def test_gemini_connection(model_name: str = "gemini-2.5-flash") -> None:
    print("=" * 70)
    print("TESTING GEMINI API CONNECTION")
    print(f"Target Model: {model_name} (Multimodal Flash)")
    print("=" * 70)

    # 1. Load environment variables from .env
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    # 2. Validate API key presence
    if not api_key or api_key.strip() == "" or api_key.strip() == "YOUR_API_KEY_HERE":
        print("\n[ERROR] Valid GEMINI_API_KEY not found in .env file.")
        print("-" * 70)
        print("Steps to resolve:")
        print("  1. Open the '.env' file in the project root folder.")
        print("  2. Replace 'YOUR_API_KEY_HERE' with your actual Google Gemini API key:")
        print("     GEMINI_API_KEY=AIzaSy...")
        print("  3. Save the file and re-run this script.")
        print("-" * 70)
        sys.exit(1)

    print("[INFO] GEMINI_API_KEY found in environment (key hidden for security).")
    print(f"[INFO] Initializing official Google Gen AI SDK client...")

    try:
        # 3. Initialize official Google Gen AI Client
        client = genai.Client(api_key=api_key.strip())

        prompt = "Reply with: Gemini API connection successful!"
        print(f"[INFO] Sending test prompt: '{prompt}'")

        # 4. Generate content using Gemini Flash
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )

        print("\n" + "=" * 70)
        print("GEMINI API RESPONSE:")
        print("=" * 70)
        if response and response.text:
            print(response.text.strip())
        else:
            print("[WARN] Received an empty response from Gemini.")
        print("=" * 70)
        print("[SUCCESS] Gemini API is configured and operational!")
        print("=" * 70)

    except errors.ClientError as e:
        print("\n[CLIENT ERROR] Request failed due to client/credential issue:")
        # Provide helpful diagnosis based on HTTP status code if available
        status_code = getattr(e, "code", None)
        message = str(e)
        if status_code in (400, 401, 403) or "API_KEY_INVALID" in message:
            print("  -> Authentication failed: The provided API key is invalid or lacks permissions.")
            print("     Verify your key in Google AI Studio: https://aistudio.google.com/")
        elif status_code == 429 or "RESOURCE_EXHAUSTED" in message:
            print("  -> Quota exceeded: You have hit the rate limit or quota limit.")
        else:
            print(f"  -> Details: {e.message if hasattr(e, 'message') else e}")

    except errors.ServerError as e:
        print("\n[SERVER ERROR] Google Gemini service encountered a temporary problem:")
        print(f"  -> Details: {e.message if hasattr(e, 'message') else e}")
        print("  -> Please try again in a few moments.")

    except errors.APIError as e:
        print(f"\n[API ERROR] Gemini API error: {e.message if hasattr(e, 'message') else e}")

    except Exception as e:
        print(f"\n[NETWORK/UNEXPECTED ERROR] Could not connect to Gemini API:")
        print(f"  -> {type(e).__name__}: {e}")
        print("  -> Please check your internet connection and proxy settings.")


if __name__ == "__main__":
    test_gemini_connection()
