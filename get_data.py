import kagglehub, shutil, os

path = kagglehub.dataset_download(
    "ealtman2019/ibm-transactions-for-anti-money-laundering-aml",
    path="HI-Small_Trans.csv",
)
print("Downloaded to:", path)

os.makedirs("data", exist_ok=True)
dest = os.path.join("data", "HI-Small_Trans.csv")
shutil.copy(path, dest)
print("Copied to", dest, "- size (MB):", round(os.path.getsize(dest) / 1e6, 1))
