# simpan sebagai siapkan_mage.py
import pandas as pd
from huggingface_hub import hf_hub_download

def baca(nama):
    lokasi = hf_hub_download(
        repo_id="yaful/MAGE",
        repo_type="dataset",
        filename=f"{nama}.csv",
    )
    df = pd.read_csv(lokasi, usecols=["text", "label"])
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    return df[df["text"].ne("")].drop_duplicates(subset=["text"])

train = baca("train")
test = baca("test")

# Label asli MAGE: 1 = manusia, 0 = AI.
manusia_train = train[train["label"].eq(1)].sample(
    n=5000, random_state=42
)
test = test[~test["text"].isin(manusia_train["text"])]

manusia_test = test[test["label"].eq(1)].sample(
    n=2500, random_state=42
)
ai_test = test[test["label"].eq(0)].sample(
    n=2500, random_state=42
)

bagian = [
    manusia_train.iloc[:1000].assign(label="human", split="design"),
    manusia_train.iloc[1000:].assign(label="human", split="calibration"),
    manusia_test.assign(label="human", split="test"),
    ai_test.assign(label="ai", split="test"),
]

hasil = pd.concat(bagian, ignore_index=True)[["text", "label", "split"]]
hasil.insert(0, "id", range(1, len(hasil) + 1))
hasil.to_csv("teks_MAGE_10000.csv", index=False)
print(hasil.groupby(["split", "label"]).size())