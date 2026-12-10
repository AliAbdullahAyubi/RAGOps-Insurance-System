
from qdrant_client import QdrantClient, models

# Connect to the local Qdrant server
client = QdrantClient(
    url="http://localhost:6333",
    timeout=10
)

# Check server connectivity
print("Connected to Qdrant!")

# Create a temporary test collection
collection_name = "ragops_setup_test"

if client.collection_exists(collection_name):
    client.delete_collection(collection_name)

client.create_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(
        size=3,
        distance=models.Distance.COSINE
    )
)

print("Test collection created successfully!")

# Insert a sample vector
client.upsert(
    collection_name=collection_name,
    points=[
        models.PointStruct(
            id=1,
            vector=[0.1, 0.2, 0.3],
            payload={
                "document": "test_document.pdf",
                "text": "This is a test insurance policy."
            }
        )
    ]
)

print("Vector inserted successfully!")

# Search for the sample vector
results = client.query_points(
    collection_name=collection_name,
    query=[0.1, 0.2, 0.3],
    limit=1,
    with_payload=True
)

print("\nSearch results:")

for point in results.points:
    print("ID:", point.id)
    print("Score:", point.score)
    print("Payload:", point.payload)

# Remove the temporary collection
client.delete_collection(collection_name)

print("\nQdrant connectivity test completed successfully!")
