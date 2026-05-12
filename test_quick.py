import pandas as pd
from model import get_model_and_tokenizer

print("Testing with first 10 samples only...")

df = pd.read_csv("./data/dataset.csv")
df_small = df.head(10)

model, tokenizer = get_model_and_tokenizer()
print(f"Model loaded! {model.config.num_hidden_layers} layers")

print("\nAll right, go to solution.py")