from pathlib import Path
import zipfile
import pandas as pd
from sklearn.model_selection import train_test_split
from method import columns

root = Path(__file__).parent
with zipfile.ZipFile(root / "breast+cancer+wisconsin+diagnostic.zip") as archive:
    df = pd.read_csv(
        archive.open("wdbc.data"), header=None, names=columns
    ).drop_duplicates()
if (
    df.isna().any().any()
    or not df.id.is_unique
    or not df.diagnosis.isin(["B", "M"]).all()
):
    raise ValueError("Check WDBC measurements, IDs and labels")
X = df.iloc[:, 2:]
split = train_test_split(
    X,
    df.diagnosis.map({"B": 0, "M": 1}),
    test_size=0.2,
    random_state=42,
    stratify=df.diagnosis,
)
train, test, _, target = split
