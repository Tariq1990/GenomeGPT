import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.model.genomic import GenomicPredictor

def main():
    print("=== Testing Sklearn Genomic Model ===\n")
    
    # Initialize model
    model = GenomicPredictor(d_model=128)
    
    # Read target sequence
    base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    seq_path = os.path.join(base_path, 'data', 'diabetus_seq.txt')
    with open(seq_path, 'r') as f:
        target_seq = f.read().strip()
    
    print(f"Target diabetus sequence: {target_seq}\n")
    
    # Test 1: Sequence WITH diabetus marker
    print("Test 1: Sequence containing diabetus marker")
    test_seq_positive = "AAATTT" + target_seq + "CCCGGG"
    emb, score, snps = model.predict(test_seq_positive)
    print(f"  Input: {test_seq_positive[:30]}...")
    print(f"  Risk Score: {score:.4f}")
    print(f"  SNPs: {snps}")
    print(f"  Expected: Score = 1.0, SNPs contains 'DIABETUS_SEQ_MATCH'")
    print(f"  Result: {'✓ PASS' if score == 1.0 and 'DIABETUS_SEQ_MATCH' in snps else '✗ FAIL'}\n")
    
    # Test 2: Sequence WITHOUT diabetus marker
    print("Test 2: Sequence without diabetus marker")
    test_seq_negative = "AAATTTCCCGGGAAATTTCCCGGG"
    emb, score, snps = model.predict(test_seq_negative)
    print(f"  Input: {test_seq_negative}")
    print(f"  Risk Score: {score:.4f}")
    print(f"  SNPs: {snps}")
    print(f"  Expected: Score = 0.0, SNPs does NOT contain 'DIABETUS_SEQ_MATCH'")
    print(f"  Result: {'✓ PASS' if score == 0.0 and 'DIABETUS_SEQ_MATCH' not in snps else '✗ FAIL'}\n")
    
    print("=== Tests Complete ===")

if __name__ == "__main__":
    main()
