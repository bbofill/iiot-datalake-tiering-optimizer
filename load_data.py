import pandas as pd

cols = (
    ['unit_number', 'time_cycles', 'op_setting_1', 'op_setting_2', 'op_setting_3']
    + [f'sensor_{i}' for i in range(1, 22)]
)

# Cargar el conjunto FD001 (o concatenar FD001..FD004)
df = pd.read_csv('CMAPSSData/train_FD001.txt', sep=r'\s+', header=None, names=cols)
print(df.shape)
print(df.head())
