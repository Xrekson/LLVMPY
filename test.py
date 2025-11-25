import requests
import json

BASE_URL = "http://localhost:8000"

def test_interface_api():
    # Check health
    response = requests.get(f"{BASE_URL}/health/")
    print("Health Check:", json.dumps(response.json(), indent=2))
    
    # Upload CSV
    with open("csvs/Steel Futures Historical Data.csv", "rb") as f:
        files = {"file": ("steel_data.csv", f, "text/csv")}
        response = requests.post(f"{BASE_URL}/upload-csv/", files=files)
        print("\nUpload Response:", json.dumps(response.json(), indent=2))
    
    # Get model info
    response = requests.get(f"{BASE_URL}/model-info/")
    print("\nModel Info:", json.dumps(response.json(), indent=2))
    
    # Test queries
    questions = [
        "What was the highest price in the dataset?",
        "What is the current price trend?",
        "Show me the biggest price drop and when it happened"
    ]
    
    for question in questions:
        payload = {"question": question, "top_k": 3}
        response = requests.post(f"{BASE_URL}/query/", json=payload)
        result = response.json()
        print(result)
        print(f"\nQuestion: {result['question']}")
        print(f"Success: {result['success']}")
        print(f"Answer: {result['answer']}")
        print("=" * 80)

if __name__ == "__main__":
    test_interface_api()