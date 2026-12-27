from pathlib import Path
import pandas as pd

# ---------- Réglages ----------
PROJET = Path("/Users/vincenzo/Projet_NLP_LLM")
ENTREE = PROJET / "Training"             # tes fichiers propres
SORTIE = PROJET / "Dataset_exp1_prompt"  # les datasets de l'expérience 1
SETS = ["simple", "definition", "detaille", "detail_varie"]
N_GENERES = 450                          # par classe, avec 50 vrais : 90/10
SEEDS = range(5)                         # 5 tirages


# ---------- 1. Charger ----------
def charger_generes(k):
    fichiers = list(ENTREE.glob(f"{k}*_propre.csv"))
    assert len(fichiers) == 1, f"il faut un seul fichier propre pour {k} dans {ENTREE}, trouvé : {fichiers}"
    return pd.read_csv(fichiers[0])[["classe", "texte"]]


def dossier_des_vrais():                 # les 50 vrais déjà tirés pour l'expérience 2
    trouves = list(PROJET.rglob("controle_50vrais_seed0.csv"))
    assert trouves, f"controle_50vrais_seed0.csv est introuvable dans {PROJET}"
    return trouves[0].parent


# ---------- 2. Construire ----------
def main():
    generes = {k: charger_generes(k) for k in SETS}
    vrais_dir = dossier_des_vrais()
    print("vrais articles pris dans", vrais_dir)
    SORTIE.mkdir(exist_ok=True)

    bilan = []
    for seed in SEEDS:
        vrais = pd.read_csv(vrais_dir / f"controle_50vrais_seed{seed}.csv")
        for k, g in generes.items():
            gen = g.groupby("classe").sample(n=N_GENERES, random_state=seed).assign(source="genere")
            s = pd.concat([vrais, gen]).sample(frac=1, random_state=seed)
            s.to_csv(SORTIE / f"exp1_{k}_seed{seed}.csv", index=False)
            for c, d in s.groupby("classe"):
                bilan.append({"set": k, "vrai": (d["source"] == "vrai").sum(),
                              "genere": (d["source"] == "genere").sum()})

    # ---------- 3. Vérifier ----------
    b = pd.DataFrame(bilan)
    print(b.groupby("set").agg(["min", "max"]))
    assert (b["vrai"] == 50).all() and (b["genere"] == N_GENERES).all(), "ratio incorrect"
    print(len(SETS) * len(SEEDS), "fichiers créés dans", SORTIE)


if __name__ == "__main__":
    main()