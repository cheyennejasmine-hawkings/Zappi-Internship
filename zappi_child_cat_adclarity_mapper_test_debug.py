import os
import time
import logging
import pandas as pd
from zappi_child_cat_adclarity_mapper import classify_ads_parent_openai, classify_ads_child_openai

# Set up logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s %(levelname)s %(message)s')

logger = logging.getLogger(__name__)

def test_sample_classification():
    try:
        # Load data
        input_file = "/Users/cheyennehawkings/Documents/ad_sample_trial.csv"
        logger.info(f"Loading data from {input_file}")
        df = pd.read_csv(input_file)
        logger.info(f"Loaded {len(df)} rows")
        
        # Show input columns
        logger.info(f"Input columns: {df.columns.tolist()}")
        
        # Classify parent categories
        logger.info("Starting parent classification...")
        classified_df = classify_ads_parent_openai(df)
        
        # Check parent results 
        parent_results = classified_df["PREDICTED_ZAPPI_PARENT_CATEGORY"].value_counts()
        logger.info(f"Parent classification results:\n{parent_results}")
        
        # Classify child categories
        logger.info("Starting child classification...")
        final_classified_df = classify_ads_child_openai(classified_df)
        
        # Check child results
        child_results = final_classified_df["PREDICTED_ZAPPI_CHILD_CATEGORY"].value_counts()
        logger.info(f"Child classification results:\n{child_results}")
        
        # Save results
        output_file = "/Users/cheyennehawkings/Documents/ad_sample_mapped_debug.csv"
        final_classified_df.to_csv(output_file, index=False)
        logger.info(f"Results saved to {output_file}")

    except Exception as e:
        logger.exception("Error in test_sample_classification")
        raise

if __name__ == "__main__":
    test_sample_classification()