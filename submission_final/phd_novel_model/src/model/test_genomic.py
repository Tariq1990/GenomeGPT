
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.model.genomic import GenomicPredictor

def main():
    print("=== Testing Genomic Model (Branch A) ===")
    model = GenomicPredictor(d_model=128)
    
    while True:
        print("\n" + "="*40)
        dna_input = input("Enter DNA sequence (or 'q' to quit): ").strip()
        
        if dna_input.lower() == 'q':
            break
            
        if not dna_input:
            continue
            
        print(f"Analyzing: {dna_input[:20]}..." if len(dna_input) > 20 else f"Analyzing: {dna_input}")
        
        emb, score, snps = model.predict(dna_input)
        
        print(f"Risk Score: {score:.4f}")
        print(f"Detected SNPs: {snps}")
        print(f"Embedding Shape: {len(emb)}")
        
    print("=== Test Complete ===")

if __name__ == "__main__":
    main()
