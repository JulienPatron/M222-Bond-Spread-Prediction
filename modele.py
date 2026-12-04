# Prévision à un mois des credit spreads corporate US
# Modèle : variations log par bucket rating x duration, ARIMAX sur les composantes principales des facteurs,
# puis prévision propre à chaque obligation : interpolation entre les buckets voisins, plus une correction par
# régression (retour vers les pairs, retournement du mois précédent)
#
# Données (dossier data/) : bonds.parquet et factors.parquet (OSBAP), bloomberg.parquet (notes S&P, Moody's,
# Fitch et nom de chaque obligation). Le script écrit ses résultats dans data/, lus par app.py.
# Les notes Bloomberg commencent en 2007 : train 2007-2016, test 2017-2024.
# Librairies : pandas, numpy, scipy, statsmodels, pyarrow

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")

DOSSIER = Path(__file__).parent / "data"     # dossier data/ à côté de ce script
DEBUT = pd.Timestamp("2007-01-31")     # premières notes Bloomberg
FIN_TRAIN = pd.Timestamp("2016-12-31")
FIN_TEST = pd.Timestamp("2024-12-31")
UN_MOIS = pd.offsets.MonthEnd(1)

# Chaque note devient un cran : AAA = 1, AA+ = 2, ..., CCC = 18, défaut = 22
ECHELLE_SP = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
              "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"]
ECHELLE_MOODY = ["Aaa", "Aa1", "Aa2", "Aa3", "A1", "A2", "A3", "Baa1", "Baa2", "Baa3",
                 "Ba1", "Ba2", "Ba3", "B1", "B2", "B3", "Caa1", "Caa2", "Caa3", "Ca", "C"]

# Classes de rating : nom, premier cran, dernier cran, cran central (pour l'interpolation)
CLASSES = [("AA et plus", 1, 4, 3), ("A", 5, 7, 6), ("BBB", 8, 10, 9),
           ("BB", 11, 13, 12), ("B", 14, 16, 15), ("CCC et moins", 17, 22, 18)]


def cran(note, echelle):
    """'BBB- *-' -> 10, 'A+u' -> 5, 'NR' -> None"""
    if not isinstance(note, str):
        return None
    note = note.replace("(P)", "").replace("(EXP)", "")   # notes provisoires
    note = note.split("*")[0].replace("/", "").strip()    # surveillance : 'BBB- *-', 'BB /*+'
    if note.endswith("u") or note.endswith("e"):          # suffixes Fitch et Moody's : 'A+u', 'Baa2e'
        note = note[:-1]
    if note in ("SD", "RD", "DDD", "DD"):                 # variantes du défaut -> D
        note = "D"
    if note in echelle:
        return echelle.index(note) + 1
    return None


def classe(n):
    for nom, premier, dernier, centre in CLASSES:
        if premier <= n <= dernier:
            return nom


def decaler(table, colonne, nom, mois):
    """Rattache à la date t la valeur de la date t + mois (mois = 1 : mois suivant, mois = -1 : mois précédent)."""
    copie = table.rename(columns={colonne: nom})
    copie["date"] = copie["date"] - mois * UN_MOIS
    return copie


# 1. Obligations et notes
bonds = pd.read_parquet(DOSSIER / "bonds.parquet")
bonds["date"] = pd.to_datetime(bonds["date"])
bonds = bonds[(bonds["cs"] > 0) & (bonds["cs"] < 0.5) & bonds["md_dur"].notna()]
bonds = bonds[(bonds["date"] >= DEBUT) & (bonds["date"] <= FIN_TEST)]

notes = pd.read_parquet(DOSSIER / "bloomberg.parquet")
notes[["note_sp", "note_moody", "note_fitch"]] = notes[["rtg_sp", "rtg_moody", "rtg_fitch"]]   # libellés, pour l'app
# Chaque libellé distinct est converti une seule fois (beaucoup plus rapide que ligne par ligne)
for colonne, echelle in [("rtg_sp", ECHELLE_SP), ("rtg_moody", ECHELLE_MOODY), ("rtg_fitch", ECHELLE_SP)]:
    conversion = {libelle: cran(libelle, echelle) for libelle in notes[colonne].dropna().unique()}
    notes[colonne] = notes[colonne].map(conversion).astype(float)

# Règle des indices Bloomberg : note médiane des trois agences ; avec deux notes, la plus basse ; avec une seule, celle-là
# (la plus basse = le cran le plus élevé)
trois = notes[["rtg_sp", "rtg_moody", "rtg_fitch"]]
notes["cran"] = np.where(trois.count(axis=1) == 3, trois.median(axis=1), trois.max(axis=1))
notes = notes.dropna(subset=["cran"])
notes["rating"] = notes["cran"].map(classe)
notes = notes.rename(columns={"rtg_sp": "cran_sp", "rtg_moody": "cran_moody", "rtg_fitch": "cran_fitch"})
bonds = bonds.merge(notes[["cusip", "date", "cran", "rating", "note_sp", "note_moody", "note_fitch",
                           "cran_sp", "cran_moody", "cran_fitch"]], on=["cusip", "date"])

# Bucket = classe de rating x duration (moins de 3 ans, 3 à 5 ans, plus de 5 ans)
bonds["duration"] = pd.cut(bonds["md_dur"], bins=[0, 3, 5, 100], labels=["court", "moyen", "long"])
bonds["bucket"] = bonds["rating"] + " | " + bonds["duration"].astype(str)

# Spread de la même obligation le mois suivant
mois_suivant = decaler(bonds[["cusip", "date", "cs"]], "cs", "cs_suivant", 1)
paires = bonds.merge(mois_suivant, on=["cusip", "date"])
paires["var_log"] = np.log(paires["cs_suivant"] / paires["cs"])

# Série à prévoir : médiane des variations log du bucket, datée du mois d'arrivée (t+1)
series = paires.groupby(["date", "bucket"])["var_log"].median().unstack()
series.index = series.index + UN_MOIS


# 2. Facteurs : PCA estimée sur le train
facteurs = pd.read_parquet(DOSSIER / "factors.parquet")
facteurs["date"] = pd.to_datetime(facteurs["date"])
facteurs = facteurs.set_index("date")

# On garde les 108 facteurs "toutes obligations" (sans suffixe _ig ni _hy)
colonnes = [c for c in facteurs.columns if not c.rstrip("*").endswith(("_ig", "_hy"))]
facteurs = facteurs[colonnes]

train = facteurs.loc[DEBUT: FIN_TRAIN - UN_MOIS]
train = train.dropna(axis=1)

moyenne, ecart_type = train.mean(), train.std()
_, _, vecteurs = np.linalg.svd((train - moyenne) / ecart_type, full_matrices=False)
z = (facteurs[train.columns] - moyenne) / ecart_type
composantes = pd.DataFrame(z.to_numpy() @ vecteurs[:10].T, index=facteurs.index,
                           columns=[f"pc{i}" for i in range(1, 11)])

# Décalage d'un mois : les composantes du mois t sont rattachées au mois t+1
composantes.index = composantes.index + UN_MOIS


# 3. Un ARIMAX par bucket
def estimer(y, p, d, q, k):
    X = composantes.loc[y.index].iloc[:, :k]
    tendance = "c" if d == 0 else "n"
    return SARIMAX(y, exog=X, order=(p, d, q), trend=tendance).fit(disp=False)


previsions, choix = [], {}
for bucket in series.columns:
    y = series[bucket]                    # un mois sans obligation reste vide : SARIMAX sait le gérer
    y = y[y.index.isin(composantes.dropna().index)]
    y_train = y[y.index <= FIN_TRAIN]

    # d : stationnaire selon ADF (p < 5 %) et KPSS (p >= 5 %) -> d = 0, sinon d = 1
    p_adf = adfuller(y_train.dropna())[1]
    p_kpss = kpss(y_train.dropna(), nlags="auto")[1]
    d = 0 if (p_adf < 0.05 and p_kpss >= 0.05) else 1

    # p, q et k : la combinaison qui minimise le BIC sur le train
    meilleur_bic, meilleur = np.inf, None
    for p in [0, 1, 2]:
        for q in [0, 1, 2]:
            for k in [1, 2, 3, 5, 10]:
                bic = estimer(y_train, p, d, q, k).bic
                if bic < meilleur_bic:
                    meilleur_bic, meilleur = bic, (p, q, k)
    p, q, k = meilleur
    choix[bucket] = {"d": d, "p": p, "q": q, "k": k}
    print(f"{bucket:22s} d={d} p={p} q={q} k={k}")

    # Test : chaque mois, on réestime sur tout le passé et on prévoit le mois suivant.
    # La dernière origine (fin 2024) donne la prévision de janvier 2025, hors échantillon.
    for origine in pd.date_range(FIN_TRAIN, FIN_TEST, freq="ME"):
        modele = estimer(y[y.index <= origine], p, d, q, k)
        mois = origine + UN_MOIS
        resultat = modele.get_forecast(1, exog=composantes.loc[[mois]].iloc[:, :k])
        bas, haut = resultat.conf_int(alpha=0.05).iloc[0]          # intervalle de confiance à 95 %
        previsions.append({"date": origine, "bucket": bucket, "prevision": resultat.predicted_mean.iloc[0],
                           "bas": bas, "haut": haut})

previsions = pd.DataFrame(previsions)


# 4. Interpolation : chaque obligation combine les 4 buckets qui l'entourent (2 classes x 2 durations)
# On le fait pour toutes les obligations présentes de fin 2016 à fin 2024 (l'app en a besoin à chaque date)
actuel = bonds[bonds["date"] >= FIN_TRAIN].merge(previsions, on=["date", "bucket"])
# Dictionnaire (date, bucket) -> valeurs du bucket : bien plus rapide que .loc, appelé 4 fois par obligation et par mois
valeurs_bucket = previsions.set_index(["date", "bucket"])[["prevision", "bas", "haut"]]
valeurs_bucket = dict(zip(valeurs_bucket.index, valeurs_bucket.itertuples(index=False)))

# Chaque bucket est placé en un point : cran central de sa classe, duration médiane de sa tranche (train)
centres_note = [centre for nom, premier, dernier, centre in CLASSES]
noms_classes = [nom for nom, premier, dernier, centre in CLASSES]
tranches = ["court", "moyen", "long"]
medianes = bonds[bonds["date"] <= FIN_TRAIN].groupby("duration")["md_dur"].median()
centres_duree = [float(medianes[t]) for t in tranches]


def voisins(x, centres):
    """Les deux centres qui entourent x et le poids du centre du bas (1 si x est dessus, 0 s'il est sur l'autre)."""
    x = min(max(x, centres[0]), centres[-1])      # au-delà des bords : on prend le bord
    haut = 1
    while haut < len(centres) - 1 and centres[haut] < x:
        haut += 1
    bas = haut - 1
    poids_bas = (centres[haut] - x) / (centres[haut] - centres[bas])
    return bas, haut, poids_bas


def interpoler(date, n, duree):
    """Moyenne pondérée des 4 buckets voisins : prévision, borne basse et borne haute de l'intervalle."""
    nb, nh, wn = voisins(n, centres_note)
    db, dh, wd = voisins(duree, centres_duree)
    prevision = bas = haut = 0
    for i_note, poids_note in [(nb, wn), (nh, 1 - wn)]:
        for i_duree, poids_duree in [(db, wd), (dh, 1 - wd)]:
            voisin = valeurs_bucket[(date, noms_classes[i_note] + " | " + tranches[i_duree])]
            poids = poids_note * poids_duree
            prevision += poids * voisin.prevision
            bas += poids * voisin.bas
            haut += poids * voisin.haut
    return prevision, bas, haut


resultats = [interpoler(date, n, duree) for date, n, duree in zip(actuel["date"], actuel["cran"], actuel["md_dur"])]
actuel[["prevision_interpolee", "bas_interpole", "haut_interpole"]] = resultats


# 5. Correction propre à chaque obligation, par régression (OLS) estimée sur le train
#    écart au bucket : log(spread / spread médian du bucket) ; une obligation chère ou bon marché tend à revenir vers ses pairs
#    variation passée : log(spread t / spread t-1) ; une partie du mouvement du mois s'annule le mois suivant (0 si absente)
niveau = bonds.groupby(["date", "bucket"])["cs"].agg(spread_median="median", obligations="size").reset_index()
niveau_suivant = decaler(niveau[["date", "bucket", "spread_median"]], "spread_median", "spread_median_suivant", 1)
mois_precedent = decaler(bonds[["cusip", "date", "cs"]], "cs", "cs_precedent", -1)

signaux = bonds[["cusip", "date", "bucket", "cs"]].merge(niveau, on=["date", "bucket"])
signaux = signaux.merge(mois_precedent, on=["cusip", "date"], how="left")
signaux["ecart"] = np.log(signaux["cs"] / signaux["spread_median"])
signaux["var_passee"] = np.log(signaux["cs"] / signaux["cs_precedent"]).fillna(0)
signaux = signaux[["cusip", "date", "spread_median", "ecart", "var_passee"]]

# Variable expliquée : variation de l'obligation moins celle du spread médian de son bucket (la part propre)
apprentissage = paires[paires["date"] < FIN_TRAIN].merge(signaux, on=["cusip", "date"])
apprentissage = apprentissage.merge(niveau_suivant, on=["date", "bucket"]).dropna(subset=["spread_median_suivant"])
part_propre = apprentissage["var_log"] - np.log(apprentissage["spread_median_suivant"] / apprentissage["spread_median"])
X = np.column_stack([np.ones(len(apprentissage)), apprentissage["ecart"], apprentissage["var_passee"]])
constante, coef_ecart, coef_variation = np.linalg.lstsq(X, part_propre, rcond=None)[0]
print(f"\nCorrection : constante {constante:+.4f}, écart au bucket {coef_ecart:+.4f}, variation passée {coef_variation:+.4f}")

# Prévision finale = interpolation des buckets + correction ; l'intervalle est décalé d'autant (approximation)
actuel = actuel.merge(signaux[["cusip", "date", "ecart", "var_passee"]], on=["cusip", "date"])
correction = constante + coef_ecart * actuel["ecart"] + coef_variation * actuel["var_passee"]
actuel["prevision_obligation"] = actuel["prevision_interpolee"] + correction
actuel["bas_obligation"] = actuel["bas_interpole"] + correction
actuel["haut_obligation"] = actuel["haut_interpole"] + correction

# Pour l'évaluation : seulement les obligations encore présentes le mois suivant
test = actuel.merge(mois_suivant, on=["cusip", "date"])


# 6. Évaluation par obligation sur le test, en relatif : erreur = variation log réalisée moins variation log prévue
#    (chaque obligation pèse pareil, quel que soit son niveau de spread) ; random walk : variation prévue nulle.
realise = np.log(test["cs_suivant"] / test["cs"])
erreurs = {"Modèle": realise - test["prevision_obligation"], "Random walk": realise}

print(f"\nObservations : {len(test)}")
for nom, e in erreurs.items():
    print(f"{nom:12s} RMSE {np.sqrt((e ** 2).mean()) * 100:.2f} % | MAE {e.abs().mean() * 100:.2f} %")

sens_juste = (np.sign(test["prevision_obligation"]) == np.sign(realise))[realise != 0].mean()
print(f"Sens prévu juste : {sens_juste:.1%}")

# Diebold-Mariano : test de Student sur l'écart mensuel moyen de perte (statistique > 0 : le modèle perd plus)
print("\nDiebold-Mariano, modèle contre random walk")
tests_dm = []
for perte, f in [("quadratique", np.square), ("absolue", np.abs)]:
    ecart = (f(erreurs["Modèle"]) - f(erreurs["Random walk"])).groupby(test["date"]).mean()
    stat, pvalue = stats.ttest_1samp(ecart, 0)
    print(f"perte {perte} : stat {stat:+.2f}, p-value {pvalue:.3f}")
    tests_dm.append({"perte": perte, "statistique": stat, "p-value": pvalue})


# 7. Sauvegarde pour l'app Streamlit, dans data/

# Buckets : prévision, intervalle et spread médian du mois, plus le spread médian réalisé le mois suivant
buckets = previsions.merge(niveau, on=["date", "bucket"]).merge(niveau_suivant, on=["date", "bucket"], how="left")
buckets.to_parquet(DOSSIER / "buckets.parquet", index=False)

# Obligations : chaque mois de fin 2016 à fin 2024, avec le spread réalisé le mois suivant quand il existe
obligations = actuel.merge(mois_suivant, on=["cusip", "date"], how="left").drop(columns=["prevision", "bas", "haut"])
obligations.to_parquet(DOSSIER / "obligations.parquet", index=False)
colonnes_historique = ["cusip", "date", "cs", "ytm", "md_dur", "bucket", "cran_sp", "cran_moody", "cran_fitch"]
bonds[colonnes_historique].to_parquet(DOSSIER / "historique.parquet", index=False)      # depuis 2007, pour la fiche ISIN
niveau.to_parquet(DOSSIER / "medianes.parquet", index=False)                           # spread médian de chaque bucket
pd.DataFrame(tests_dm).to_csv(DOSSIER / "diebold_mariano.csv", index=False)
with open(DOSSIER / "parametres.json", "w", encoding="utf-8") as f:
    json.dump({"classes": CLASSES, "centres_duree": centres_duree, "choix": choix,
               "correction": {"constante": constante, "ecart": coef_ecart, "variation_passee": coef_variation}},
              f, ensure_ascii=False)
print(f"\nFichiers de l'app écrits dans {DOSSIER}")
