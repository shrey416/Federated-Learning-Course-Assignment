import pandas as pd, re, numpy as np
df = pd.read_csv('FL_data.csv', low_memory=False)
def clean_num(x):
    cleaned = re.sub(r'[^0-9.-]', '', str(x))
    return float(cleaned) if cleaned and cleaned != '-' else np.nan
num_cols = ['Age', 'Annual_Income', 'Num_of_Loan', 'Num_Bank_Accounts', 'Num_Credit_Card', 'Interest_Rate', 'Num_Credit_Inquiries']
df_cleaned = df[num_cols].applymap(clean_num)
print('Without clipping:')
print(df_cleaned.corr())
df_clipped = df_cleaned.clip(df_cleaned.quantile(0.01), df_cleaned.quantile(0.99), axis=1)
print('\nWith clipping:')
print(df_clipped.corr())
