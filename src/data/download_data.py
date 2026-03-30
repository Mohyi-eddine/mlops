import os
import hashlib

RAW_PATH = os.path.join("data", "raw", "creditcard.csv")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(os.path.join("data", "raw"), exist_ok=True)

    if not os.path.exists(RAW_PATH):
        print("❌ Dataset introuvable :", RAW_PATH)
        print("\n✅ À faire :")
        print("1) Télécharge le dataset 'Credit Card Fraud Detection' (creditcard.csv)")
        print("2) Place le fichier ici : data/raw/creditcard.csv")
        print("3) Relance ensuite ce script.")
        raise SystemExit(1)

    size_mb = os.path.getsize(RAW_PATH) / (1024 * 1024)
    file_hash = sha256_file(RAW_PATH)

    print("✅ Dataset trouvé :", RAW_PATH)
    print(f"📦 Taille : {size_mb:.2f} MB")
    print(f"🔐 SHA256 : {file_hash}")

    # On sauvegarde l'empreinte pour la reproductibilité
    os.makedirs("configs", exist_ok=True)
    with open(os.path.join("configs", "data_fingerprint.txt"), "w", encoding="utf-8") as f:
        f.write(f"path={RAW_PATH}\n")
        f.write(f"sha256={file_hash}\n")
        f.write(f"size_mb={size_mb:.2f}\n")

    print("✅ Empreinte sauvegardée dans configs/data_fingerprint.txt")


if __name__ == "__main__":
    main()