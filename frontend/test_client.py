from frontend.api_client import LegalRAGClient

client = LegalRAGClient()

try:
    print("Health:", client.health_check())

    question = "What is the data retention period?"

    for event in client.ask_stream(question):
        print(event)

finally:
    client.close()
