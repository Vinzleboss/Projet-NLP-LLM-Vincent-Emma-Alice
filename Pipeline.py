import html
from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd

# ---------- Réglages ----------
PROJET = Path("/Users/vincenzo/Projet_NLP_LLM")
ENTREE = PROJET / "Dataset_exp1_prompt"  # tes fichiers propres
SORTIE = PROJET / "Dataset_exp2_ratio"   # les datasets prêts
AG_NEWS = PROJET / "ag_news"             # les vrais articles téléchargés
URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
RATIOS = [10, 15, 20, 25, 50]            # % de vrais articles
TOTAL = 500                              # textes par classe dans chaque train
N_VAL = 500                              # vrais articles par classe pour la validation
SEEDS = range(5)                         # 5 tirages
CLASSES = {"1": "World", "2": "Sports", "3": "Business", "4": "Sci/Tech"}


# ---------- 1. Charger ----------
def charger_vrais(nom):
    AG_NEWS.mkdir(exist_ok=True)
    if not (AG_NEWS / nom).exists():
        print("téléchargement de", nom)
        urlretrieve(URL + nom, AG_NEWS / nom)
    d = pd.read_csv(AG_NEWS / nom, header=None, names=["classe", "titre", "corps"], dtype=str)
    d["classe"] = d["classe"].map(CLASSES)
    d = d.dropna()
    t = d["titre"] + ": " + d["corps"]
    # répare les restes de HTML d'AG News (#39; quot; <b> \)
    t = t.str.replace(r"\s*(?<!&)#39;", "'", regex=True)
    t = t.str.replace(r"(?<!&)(#\d+|quot|lt|gt|amp);", r"&\1;", regex=True)
    t = t.map(html.unescape).str.replace(r"<[^>]+>|\\", " ", regex=True)
    d["texte"] = t.str.replace(r"\s+", " ", regex=True).str.strip()
    return d[["classe", "texte"]]


def charger_generes():
    fichiers = list(ENTREE.glob("detail_varie*_propre.csv"))
    assert len(fichiers) == 1, f"il faut un seul fichier detail_varie dans {ENTREE}, trouvé : {fichiers}"
    print("textes générés :", fichiers[0].name)
    return pd.read_csv(fichiers[0])[["classe", "texte"]]


def simplifier(textes):                  # pour comparer sans casse ni ponctuation
    return textes.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()


# ---------- 2. Tirer ----------
def tirer(d, n, seed, source):
    return d.groupby("classe").sample(n=n, random_state=seed).assign(source=source)


# ---------- 3. Construire ----------
def main():
    generes = charger_generes()
    train, test = charger_vrais("train.csv"), charger_vrais("test.csv")

    # enlève du train les copies du test et les doublons
    cle = simplifier(train["texte"])
    train = train[~cle.isin(simplifier(test["texte"])) & ~cle.duplicated()]

    # split : la validation est mise de côté, le reste sert aux trains
    val = train.groupby("classe").sample(n=N_VAL, random_state=0)
    train = train.drop(val.index)

    SORTIE.mkdir(exist_ok=True)
    val.to_csv(SORTIE / "validation.csv", index=False)
    test.to_csv(SORTIE / "test.csv", index=False)

    bilan = []
    for seed in SEEDS:
        vrais = tirer(train, TOTAL, seed, "vrai")
        gen = tirer(generes, TOTAL - TOTAL * min(RATIOS) // 100, seed, "genere")

        sets = {f"controle_{TOTAL}vrais": vrais}
        for pct in RATIOS:
            n = TOTAL * pct // 100       # nombre de vrais par classe
            petits = vrais.groupby("classe").head(n)
            sets[f"controle_{n}vrais"] = petits
            sets[f"exp2_{100 - pct}_{pct}"] = pd.concat(
                [petits, gen.groupby("classe").head(TOTAL - n)])

        for nom, s in sets.items():
            s.sample(frac=1, random_state=seed).to_csv(SORTIE / f"{nom}_seed{seed}.csv", index=False)
            for c, g in s.groupby("classe"):
                bilan.append({"set": nom, "vrai": (g["source"] == "vrai").sum(),
                              "genere": (g["source"] == "genere").sum()})

    # ---------- 4. Vérifier ----------
    b = pd.DataFrame(bilan).groupby("set").agg(["min", "max"])
    print(b)
    for col in ("vrai", "genere"):
        assert (b[col]["min"] == b[col]["max"]).all(), f"classes déséquilibrées : {col}"
    print("validation :", len(val), "| test :", len(test))
    print(len(SEEDS) * len(sets) + 2, "fichiers créés dans", SORTIE)


if __name__ == "__main__":
    main()