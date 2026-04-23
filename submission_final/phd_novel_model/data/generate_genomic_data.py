import random
import os

def generate_dna(length=100):
    return ''.join(random.choices('ACGT', k=length))

target_seq = "TAGCTAGCTAGC"
data = []

# Generate 50 positives (with target seq) and 50 negatives
for _ in range(50):
    # Insert target in random position
    prefix_len = random.randint(0, 100)
    suffix_len = 100 - prefix_len
    seq = generate_dna(prefix_len) + target_seq + generate_dna(suffix_len)
    data.append((seq, 1))

for _ in range(50):
    seq = generate_dna(112) # Match length roughly
    # Ensure no target seq
    while target_seq in seq:
        seq = generate_dna(112)
    data.append((seq, 0))

random.shuffle(data)

os.makedirs('data', exist_ok=True)
with open('data/diabetes_genomics_sequences.csv', 'w') as f:
    f.write("sequence,label\n")
    for seq, label in data:
        f.write(f"{seq},{label}\n")

print(f"Generated {len(data)} sequences in data/diabetes_genomics_sequences.csv")
