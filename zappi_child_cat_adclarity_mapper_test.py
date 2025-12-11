import os
import time
import logging
import pandas as pd
import numpy as np

from zappi_child_cat_adclarity_mapper import classify_ads_parent_openai, classify_ads_child_openai
from zappi_child_cat_adclarity_mapper_v2 import classify_ad_multimodal

# --- Test Script ---
if __name__ == "__main__":

    try:
        logger = logging.getLogger("classify_ads_openai")
        logger.setLevel(logging.DEBUG)

        input_file = "/Users/cheyennehawkings/Documents/Batch4_trial.csv"
        output_file = "/Users/cheyennehawkings/Documents/Batch4_results.csv"
        print(f"Loading input file: {input_file}")
        df = pd.read_csv(input_file).reset_index(drop=True)
        print("Data loaded successfully.")
        print("First 5 rows of input data:")
        print(df.head(5).to_string(index=False))

        # Check for already processed rows
        processed_indices = set()
        if os.path.exists(output_file):
            try:
                processed_df = pd.read_csv(output_file)
                if 'index' in processed_df.columns:
                    processed_indices = set(processed_df['index'])
                else:
                    processed_indices = set(processed_df.index)
                print(f"Found {len(processed_indices)} previously processed rows in output file.")
            except Exception as e:
                print(f"Warning: Could not read output file: {e}")

        # Open output file for appending, write header if new
        write_header = not os.path.exists(output_file)
        # For timing and token usage
        times = {k: [] for k in ['childcat_original', 'childcat_multimodal', 'childcat_multimodal_no_parent', 'childcat_multimodal_no_second_cat']}
        tokens = {k: [] for k in ['childcat_original', 'childcat_multimodal', 'childcat_multimodal_no_parent', 'childcat_multimodal_no_second_cat']}
        with open(output_file, 'a', newline='', encoding='utf-8') as f:
            for idx, row in df.iterrows():
                if idx in processed_indices:
                    print(f"Skipping row {idx} (already processed)")
                    continue
                try:
                    from zappi_child_cat_adclarity_mapper import ZAPPI_CHILD_CATEGORIES_BY_PARENT
                    # --- Original pipeline ---
                    t0 = time.time()
                    row_df = pd.DataFrame([row])
                    classified_df = classify_ads_parent_openai(row_df.copy(), analyze_video=False)
                    classified_df = classify_ads_child_openai(classified_df)
                    childcat_original = classified_df.get('PREDICTED_ZAPPI_CHILD_CATEGORY', pd.Series([np.nan])).iloc[0]
                    t1 = time.time()
                    times['childcat_original'].append(t1-t0)
                    tokens['childcat_original'].append(np.nan)  # Not tracked for this test

                    # --- Multimodal pipeline ---
                    parent = classified_df.get('PREDICTED_ZAPPI_PARENT_CATEGORY', pd.Series([""])).iloc[0]
                    if parent and str(parent).strip() in ZAPPI_CHILD_CATEGORIES_BY_PARENT:
                        children = ZAPPI_CHILD_CATEGORIES_BY_PARENT[str(parent).strip()]
                    else:
                        children = []
                        for child_list in ZAPPI_CHILD_CATEGORIES_BY_PARENT.values():
                            children.extend(child_list)
                        seen = set()
                        children = [x for x in children if not (x in seen or seen.add(x))]
                    t2 = time.time()
                    multimodal_result, mm_tokens = classify_ad_multimodal(row, parent, children, debug=True, return_token_usage=True)
                    t3 = time.time()
                    times['childcat_multimodal'].append(t3-t2)
                    tokens['childcat_multimodal'].append(mm_tokens)

                    # --- Test 2: Remove 'ADVERTISER_SECOND_CATEGORY' and test OpenAI call ---
                    row_no_parent = row.copy()
                    if 'ADVERTISER_SECOND_CATEGORY' in row_no_parent:
                        del row_no_parent['ADVERTISER_SECOND_CATEGORY']
                    children_all = []
                    for child_list in ZAPPI_CHILD_CATEGORIES_BY_PARENT.values():
                        children_all.extend(child_list)
                    seen_all = set()
                    children_all = [x for x in children_all if not (x in seen_all or seen_all.add(x))]
                    t4 = time.time()
                    multimodal_result_no_parent, mm_tokens_no_parent = classify_ad_multimodal(row_no_parent, '', children_all, debug=True, return_token_usage=True)
                    t5 = time.time()
                    times['childcat_multimodal_no_parent'].append(t5-t4)
                    tokens['childcat_multimodal_no_parent'].append(mm_tokens_no_parent)

                    # --- Test 3: Remove only 'ADVERTISER_SECOND_CATEGORY' but still use determined parent ---
                    row_no_second_cat = row.copy()
                    if 'ADVERTISER_SECOND_CATEGORY' in row_no_second_cat:
                        del row_no_second_cat['ADVERTISER_SECOND_CATEGORY']
                    t6 = time.time()
                    multimodal_result_no_second_cat, mm_tokens_no_second_cat = classify_ad_multimodal(row_no_second_cat, parent, children, debug=True, return_token_usage=True)
                    t7 = time.time()
                    times['childcat_multimodal_no_second_cat'].append(t7-t6)
                    tokens['childcat_multimodal_no_second_cat'].append(mm_tokens_no_second_cat)

                    # --- Save result ---
                    result_row = row.to_dict()
                    result_row['index'] = idx
                    result_row['childcat_original'] = childcat_original
                    result_row['childcat_multimodal'] = multimodal_result
                    result_row['childcat_multimodal_no_parent'] = multimodal_result_no_parent
                    result_row['childcat_multimodal_no_second_cat'] = multimodal_result_no_second_cat
                    result_df = pd.DataFrame([result_row])
                    result_df.to_csv(f, header=write_header, index=False)
                    write_header = False
                    print(f"Row {idx} processed and saved.")
                except Exception as e:
                    import traceback
                    print(f"Error processing row {idx}: {e}")
                    traceback.print_exc()
                    continue
        print(f"\nAll rows processed. Results saved to '{output_file}'.")

        # Print average processing time and token usage
        print("\n--- Average Processing Time (seconds) ---")
        for k, v in times.items():
            if v:
                print(f"{k}: {np.nanmean(v):.2f}s")
        print("\n--- Average Token Usage ---")
        for k, v in tokens.items():
            vals = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
            if vals:
                print(f"{k}: {np.mean(vals):.1f} tokens")
    except FileNotFoundError:
        print("Error: 'testdataframe_childcatclassification.csv' not found.")
    except Exception as e:
        print(f"An error occurred: {e}")
