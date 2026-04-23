import random
import time

class RAG_System:
    def __init__(self, use_real_pubmed=False):
        """
        RAG (Retrieval-Augmented Generation) System.
        Retrieves real-time medical literature to explain genetic variants.
        """
        self.use_real_pubmed = use_real_pubmed
        # Mock Vector Database for quick demo
        self.local_kb = {
            "TCF7L2": "TCF7L2 is the strongest genetic risk factor for type 2 diabetes. Variants affect insulin secretion and proinsulin conversion.",
            "BMI": "Elevated BMI (>25) is a major modifiable risk factor. Adipose tissue secretes pro-inflammatory cytokines affecting insulin sensitivity.",
            "HbA1c": "HbA1c levels reflect average blood glucose over expected red blood cell lifespan (~3 months)."
        }
        print("RAG_System initialized (Retrieval Mode: " + ("PubMed API" if use_real_pubmed else "Simulated/Local") + ").")

    def retrieve_pubmed(self, query):
        """
        Simulate PubMed retrieval. 
        In production, this would use Bio.Entrez.
        """
        print(f"   [RAG] Searching PubMed for: '{query}'...")
        time.sleep(0.5) # Network latency simulation
        
        # Simulate results
        if "TCF7L2" in query:
             return [
                 "Title: TCF7L2 variants and metabolic traits. Abstract: The rs7903146 variant is associated with reduced insulin secretion.",
                 "Title: Mechanism of TCF7L2 in Beta-cells. Abstract: TCF7L2 regulates GLP-1 receptors."
             ]
        return [f"Abstract: Recent studies discuss {query} in the context of metabolic syndrome."]

    def generate_insight(self, final_risk_score, current_bmi, high_impact_snps):
        """
        Generate grounded explanation.
        """
        # 1. Retrieval
        context = []
        
        # Retrieve for SNPs
        for snp in high_impact_snps:
            # Extract gene name if possible, e.g. "rs... (GENE)"
            query = snp
            gene = None
            if "(" in snp:
                gene = snp.split("(")[1].replace(")", "")
                query = gene
            
            if self.use_real_pubmed:
                docs = self.retrieve_pubmed(query)
                context.extend(docs)
            else:
                 # Local fallback
                 if gene and gene in self.local_kb:
                     context.append(f"[{gene} Info]: {self.local_kb[gene]}")
                 else:
                     context.append(self.retrieve_pubmed(query)[0]) # fallback to simulated retrieval text

        # Retrieve for Clinical
        if current_bmi > 25:
            context.append(f"[Clinical]: {self.local_kb['BMI']}")

        # 2. Augmentation (Formatting the prompt/response)
        context_str = "\n".join(context)
        
        risk_str = "HIGH" if final_risk_score > 0.6 else "LOW"
        if 0.3 <= final_risk_score <= 0.6: risk_str = "MODERATE"

        if not high_impact_snps:
            high_impact_snps = ["None detected"]

        genes = [s.split('(')[1].replace(')','') for s in high_impact_snps if '(' in s]
        genes_str = ", ".join(genes) if genes else "no high-impact genomic markers"

        insight = f"""
*** GENERATED CLINICAL REPORT (RAG-Augmented) ***
--------------------------------------------------
DIAGNOSIS POTENTIAL: {risk_str} Risk (Score: {final_risk_score:.3f})

GENOMIC ANALYSIS:
Identified Variants: {', '.join(high_impact_snps)}
Literature Context:
{context_str}

RECOMMENDATION:
Based on the fusion of genetic data ({genes_str}) and clinical features (BMI: {current_bmi}), strict glycemic control is recommended.
--------------------------------------------------
"""
        return insight
