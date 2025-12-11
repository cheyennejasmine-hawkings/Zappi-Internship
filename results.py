import pandas as pd

df = pd.read_csv('/Users/cheyennehawkings/Documents/Batch4_results.csv')
cols = [ 'childcat_multimodal', 'childcat_multimodal_no_parent', 'childcat_multimodal_no_second_cat']
diff_rows = df[df[cols].nunique(axis=1) > 1]
print(diff_rows[['index', 'Brand'] + cols])