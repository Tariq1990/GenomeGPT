
import sys
import os
import unittest

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.model.genomic import GenomicPredictor

class TestGenomicModelUpdate(unittest.TestCase):
    def setUp(self):
        self.model = GenomicPredictor(d_model=128)
        # Read the target sequence
        base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        seq_path = os.path.join(base_path, 'data', 'diabetus_seq.txt')
        with open(seq_path, 'r') as f:
            self.target_seq = f.read().strip()

    def test_positive_case(self):
        """Test with input containing the diabetus sequence."""
        # Input that contains the sequence
        dna_input = "AAATTT" + self.target_seq + "CCCGGG"
        emb, score, snps = self.model.predict(dna_input)
        
        self.assertEqual(score, 1.0, "Score should be 1.0 when diabetus sequence is present")
        self.assertIn("DIABETUS_SEQ_MATCH", snps, "Should detect DIABETUS_SEQ_MATCH")

    def test_negative_case(self):
        """Test with input NOT containing the diabetus sequence."""
        # Input that does NOT contain the sequence
        dna_input = "AAATTTCCCGGG" 
        # Ensure we don't accidentally include it
        if self.target_seq in dna_input:
            dna_input = "ZZZZZZZZ" # invalid chars but safe for string check
            
        emb, score, snps = self.model.predict(dna_input)
        
        self.assertEqual(score, 0.0, "Score should be 0.0 when diabetus sequence is NOT present")
        self.assertNotIn("DIABETUS_SEQ_MATCH", snps, "Should NOT detect DIABETUS_SEQ_MATCH")

if __name__ == '__main__':
    unittest.main()
