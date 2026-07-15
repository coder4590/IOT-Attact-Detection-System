import chromadb
from sentence_transformers import SentenceTransformer

# 1. Create Vector Database
client = chromadb.Client()
collection = client.create_collection("iot_attacks")

# 2. Load embedding model (converts text to vectors)
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3. Sample attack data
attacks = [
    "SYN flood attack detected at port 443 with high packet rate",
    "UDP flood attack targeting DNS server, 10,000 packets/sec",
    "Normal traffic flow, no anomalies detected",
    "Port scan detected from external IP 192.168.1.100",
    "MQTT publish flood in IoT sensor network"
]

# 4. Convert text to vectors and store
for i, attack in enumerate(attacks):
    vector = model.encode(attack).tolist()
    collection.add(
        embeddings=[vector],
        documents=[attack],
        ids=[str(i)]
    )

print("✅ Attack data stored in Vector DB")

# 5. Search: Find similar attacks
query = "flood attack on network"
query_vector = model.encode(query).tolist()

results = collection.query(
    query_embeddings=[query_vector],
    n_results=2
)

print("\n🔍 Query:", query)
print("📋 Results:")
for doc in results['documents'][0]:
    print(f"  - {doc}")