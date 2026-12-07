# Bond Spread Prediction

App : https://m222-bond-spread-prediction.streamlit.app

OSBAP : Open Source Bond Asset Pricing (https://openbondassetpricing.com), source des données obligataires.

## Ce que fait le projet

On essaye de prévoir la variation à un mois du spread de crédit de chaque obligation d'entreprise américaine (données OSBAP, notes Bloomberg). On teste ensuite une stratégie long/short.

### Modèle (`modele.py`)

Apprentissage de 2007 à 2016, test de 2017 à 2024. La cible est la variation log du spread sur un mois.

1. **Buckets.** Chaque obligation est classée selon deux critères :
   - sa note : la médiane des trois agences, en 6 classes de AA et + à CCC et - ;
   - sa duration : court (moins de 3 ans), moyen (3 à 5 ans) ou long (plus de 5 ans).

   On obtient 18 buckets. La série de chaque bucket est la médiane mensuelle des variations de spread.
2. **Facteurs.** On fait une PCA sur les facteurs mensuels OSBAP estimée sur l'apprentissage.
3. **Un ARIMAX par bucket.** On choisit :
   - la différenciation par les tests ADF et KPSS ;
   - les ordres p et q et le nombre de composantes par le BIC.

   Sur le test, le modèle est réestimé chaque mois sur tout le passé puis il prévoit le mois suivant avec un intervalle à 95 %. En pratique, le BIC retient presque partout p = q = 0 et une seule composante.
4. **Passage à l'obligation.** La prévision d'une obligation est une interpolation entre les 4 buckets voisins de sa note et de sa duration.
5. **Correction propre à l'obligation.** On estime par OLS deux effets de retour à la moyenne :
   - l'écart du spread de l'obligation à la médiane de son bucket ;
   - sa variation du mois passé.
6. **Évaluation sur le test,** contre la prévision naïve (spread inchangé) :
   - RMSE de 23,56 % contre 24,38 % ;
   - sens de variation juste dans 55,2 % des cas ;
   - tests de Diebold-Mariano significatifs (p < 0,001).

### Stratégie (`backtest.py`)

Chaque fin de mois, dans chaque bucket :
- on achète les 10 % d'obligations dont le modèle prévoit la plus forte baisse de spread.
- on vend à découvert les 10 % dont il prévoit la plus forte hausse.

Les montants long et short sont neutres en DTS (duration × spread), donc hedgés au mouvement général des spreads.

Le gain mensuel est la variation de spread × duration + le carry (spread / 12). En cas de défaut, on perd 60 % (recouvrement de 40 %). Les frais valent la moitié du bid-ask selon la note, payée sur les montants échangés.

On compare trois versions :
- la stratégie avec frais ;
- la même stratégie sans frais ;
- une sélection au hasard sans frais (moyenne de 100 tirages).

Résultats :

| Version | Rendement annuel | Sharpe |
| --- | --- | --- |
| Avec frais | 0,6 % | 0,56 |
| Sans frais | 4,2 % | 3,77 |
| Hasard | 0,0 % | 0,04 |

Le signal existe, mais les frais (3,6 % par an) en absorbent l'essentiel.

### App

- **Dashboard :** les obligations à acheter et à vendre selon la prévision du mois et le détail de la prévision pour chaque obligation.
- **Backtest :** l'évaluation du modèle et les résultats de la stratégie.

## Fichiers

| Fichier | Contenu |
| --- | --- |
| `modele.py` | modèle de prévision du spread à un mois, écrit ses résultats dans `outputs/` |
| `backtest.py` | stratégie long/short contre tirages aléatoires, écrit `outputs/backtest_*` |
| `Credit_spreads_modele_backtest.ipynb` | notebook : étude des données, modèle et backtest commentés pas à pas |
| `app.py` | app Streamlit (Dashboard, Backtest) |
| `requirements.txt` | librairies Python |
| `data/bonds.parquet` | panel mensuel OSBAP des obligations : spread, yield, duration, maturité |
| `data/factors.parquet` | facteurs mensuels OSBAP |
| `data/bloomberg.parquet` | notes S&P, Moody's et Fitch, noms des obligations (Bloomberg) |
| `outputs/buckets.parquet` | prévision mensuelle par bucket (note x duration) |
| `outputs/obligations.parquet` | prévision mensuelle par obligation |
| `outputs/parametres.json` | paramètres estimés du modèle |
| `outputs/diebold_mariano.csv` | tests de Diebold-Mariano, modèle contre prévision naïve |
| `outputs/console.txt` | sortie console de `modele.py` |
| `outputs/backtest_evolution.parquet` | valeur mensuelle du portefeuille : stratégie avec et sans frais, moyenne et IC 95 % des tirages |
| `outputs/backtest_stats.csv` | indicateurs du backtest |
