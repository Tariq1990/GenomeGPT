import pandas as pd
from Bio import SeqIO
import os

class DiabetesDataLoader:
    def __init__(self):
        """
        Initialize the Data Loader.
        """
        print("DiabetesDataLoader initialized.")

    def load_clinical_data(self, filepath):
        """
        Load clinical data from a CSV file.
        
        Args:
            filepath (str): Path to the CSV file.
            
        Returns:
            pd.DataFrame: Loaded data.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Clinical data file not found: {filepath}")
            
        try:
            df = pd.read_csv(filepath)
            # Basic validation
            required_cols = ['bmi', 'age', 'hba1c', 'family_history', 'sedentary_hours']
            missing = [col for col in required_cols if col not in df.columns]
            if missing:
                print(f"Warning: Missing columns in CSV: {missing}. Ensure data is formatted correctly.")
            
            print(f"Loaded {len(df)} clinical records from {filepath}")
            return df
        except Exception as e:
            raise Exception(f"Error reading clinical CSV: {e}")

    def load_genomic_data(self, filepath):
        """
        Load genomic data (DNA sequence) from a FASTA file.
        Returns the first sequence found in the file.
        
        Args:
            filepath (str): Path to the FASTA file.
            
        Returns:
            str: DNA sequence.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Genomic data file not found: {filepath}")

        try:
            # SeqIO.parse returns an iterator. We take the first record.
            for record in SeqIO.parse(filepath, "fasta"):
                seq = str(record.seq)
                print(f"Loaded genomic sequence (length {len(seq)}) from {filepath}")
                return seq
            
            print("Warning: FASTA file appeared empty.")
            return ""
        except Exception as e:
            raise Exception(f"Error reading FASTA file: {e}")
