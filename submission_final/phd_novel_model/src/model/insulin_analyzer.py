from Bio.Seq import Seq
from Bio.SeqUtils import gc_fraction
import yaml

class InsulinAnalyzer:
    def __init__(self, config_path="config/parameters.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.analysis_config = self.config.get('insulin_analysis', {})
        self.motifs = self.analysis_config.get('motifs', [])

    def analyze_sequence(self, sequence_str):
        """
        Perform basic analysis on a DNA sequence.
        
        Args:
            sequence_str (str): The DNA sequence.
            
        Returns:
            dict: Analysis results.
        """
        try:
            seq = Seq(sequence_str)
            
            # Basic stats
            length = len(seq)
            gc = gc_fraction(seq) * 100
            
            # Protein translation (assuming standard table)
            # Warning: Length should be multiple of 3 for clean translation, 
            # or we handle exceptions.
            try:
                protein = seq.translate()
            except Exception:
                protein = "Translation failed (check length)"

            # Motif search
            motif_counts = {}
            for motif in self.motifs:
                motif_counts[motif] = seq.count(motif)

            return {
                "length": length,
                "gc_content": gc,
                "protein_translation": str(protein),
                "motif_counts": motif_counts
            }
        except Exception as e:
            return {"error": str(e)}
