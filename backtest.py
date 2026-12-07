from pathlib import Path

import numpy as np
import pandas as pd

NB_TIRAGES = 100
RECOUVREMENT = 0.40
MONTANT_DEPART = 1000

DOSSIER = Path(__file__).parent / "data"
SORTIES = Path(__file__).parent / "outputs"
DEBUT = pd.Timestamp("2016-12-31")
FIN = pd.Timestamp("2024-11-30")
UN_MOIS = pd.offsets.MonthEnd(1)

obligs = pd.read_parquet(SORTIES / "obligations.parquet")
bonds = pd.read_parquet(DOSSIER / "bonds.parquet", columns=["cusip", "date", "cs"])
bbg = pd.read_parquet(DOSSIER / "bloomberg.parquet", columns=["cusip", "date", "rtg_sp", "rtg_fitch"])
for table in (obligs, bonds, bbg):
    table["date"] = pd.to_datetime(table["date"])

# Poids de chaque bucket : sa part dans le nombre d'obligations fin 2016
poids_bucket = obligs.loc[obligs["date"] <= DEBUT, "bucket"].value_counts(normalize=True)

# Frais : moitié du bid-ask par cran de note, en pb
BID_ASK = {1: 28.4, 2: 28.4, 3: 26.6, 4: 26.6, 5: 30.0, 6: 30.0, 7: 30.0, 8: 36.3, 9: 36.3, 10: 36.3,
           11: 38.4, 12: 38.4, 13: 38.4, 14: 44.4, 15: 44.4, 16: 44.4}
for cran in range(17, 23):
    BID_ASK[cran] = 65.7
obligs["frais"] = obligs["cran"].round().astype(int).map(BID_ASK) / 10000 / 2

# P&L d'un mois pour 1 $ long : (spread t - spread t+1) x duration
# Spread t+1 manquant : spread OSBAP brut (sorti par le filtre < 50 %), sinon spread inchangé (call, sortie)
brut = bonds.rename(columns={"cs": "cs_brut_suivant"})
brut["date"] = brut["date"] - UN_MOIS
obligs = obligs.merge(brut, on=["cusip", "date"], how="left")
obligs["cs_suivant"] = obligs["cs_suivant"].fillna(obligs["cs_brut_suivant"]).fillna(obligs["cs"])
obligs["pnl"] = ((obligs["cs"] - obligs["cs_suivant"]) * obligs["md_dur"]).astype(float)

# Défaut : premier mois noté D chez S&P ou Fitch (Moody's n'a pas de note D), perte de 1 - recouvrement
bbg = bbg.sort_values(["cusip", "date"])
bbg["defaut"] = bbg["rtg_sp"].isin(["D", "SD", "RD"]) | bbg["rtg_fitch"].isin(["D", "SD", "RD"])
bbg["defaut"] &= ~bbg.groupby("cusip")["defaut"].shift(1, fill_value=False)
bbg["date"] = bbg["date"] - UN_MOIS
obligs = obligs.merge(bbg[["cusip", "date", "defaut"]], on=["cusip", "date"], how="left")
obligs.loc[obligs["defaut"].eq(True), "pnl"] = RECOUVREMENT - 1
obligs["dts"] = obligs["md_dur"] * obligs["cs"]


def decouper():
    """Univers découpé par (mois, bucket) une seule fois, en tableaux numpy : sinon trop long avec les tirages."""
    univers = obligs[(obligs["tmat"] >= 1) & obligs["prevision_obligation"].notna() & (obligs["date"] <= FIN)]
    univers = univers.rename(columns={"prevision_obligation": "signal"})
    colonnes = ["cusip", "signal", "dts", "pnl", "cs", "frais"]
    return {cle: {c: g[c].to_numpy() for c in colonnes} for cle, g in univers.groupby(["date", "bucket"])}


def backtest(groupes, hasard=None):
    """Long/short 10 % par bucket, neutre en DTS. hasard : générateur aléatoire (benchmark), None : modèle."""
    montant_ptf = MONTANT_DEPART
    ancien_ptf = {}
    mois = sorted({date for date, bucket in groupes})
    pnl_par_mois, evol_ptf, carry_par_mois, frais_par_mois = [], [], [], []

    for date in mois:
        pnl_mois = carry_mois = frais_mois = 0
        nouveau_ptf = {}

        for bucket in poids_bucket.index:
            g = groupes.get((date, bucket))
            if g is None:
                continue
            nb = int(round(len(g["cusip"]) / 10))
            if nb == 0:
                continue

            # top : plus forte baisse de spread prévue (long) ; flop : plus forte hausse (short)
            if hasard is None:      # à égalité de prévision, la première obligation passe devant (comme nsmallest)
                top = np.argsort(g["signal"], kind="stable")[:nb]
                flop = np.argsort(-g["signal"], kind="stable")[:nb]
            else:
                tirage = hasard.choice(len(g["cusip"]), 2 * nb, replace=False)
                flop, top = tirage[:nb], tirage[nb:]

            # Neutralité DTS : montant long x DTS long = montant short x DTS short
            dts_top, dts_flop = g["dts"][top].mean(), g["dts"][flop].mean()
            montant_top = montant_ptf * poids_bucket[bucket] * dts_flop / (dts_flop + dts_top)
            montant_flop = montant_ptf * poids_bucket[bucket] * dts_top / (dts_flop + dts_top)

            for c, f in zip(g["cusip"][top], g["frais"][top]):
                nouveau_ptf[c] = (montant_top / nb, f)
            for c, f in zip(g["cusip"][flop], g["frais"][flop]):
                nouveau_ptf[c] = (-montant_flop / nb, f)

            # Obligations équipondérées ; carry = spread / 12 (taux couvert)
            pnl_spread = g["pnl"][top].mean() * montant_top - g["pnl"][flop].mean() * montant_flop
            carry = g["cs"][top].mean() / 12 * montant_top - g["cs"][flop].mean() / 12 * montant_flop
            pnl_mois += pnl_spread + carry
            carry_mois += carry

        # Frais sur la variation de montant de chaque ligne
        for c in set(ancien_ptf) | set(nouveau_ptf):
            m_new, f_new = nouveau_ptf.get(c, (0, 0))
            m_old, f_old = ancien_ptf.get(c, (0, 0))
            frais_mois += abs(m_new - m_old) * (f_new if c in nouveau_ptf else f_old)

        pnl_mois -= frais_mois
        montant_ptf += pnl_mois
        ancien_ptf = nouveau_ptf
        pnl_par_mois.append(pnl_mois)
        evol_ptf.append(montant_ptf)
        carry_par_mois.append(carry_mois)
        frais_par_mois.append(frais_mois)

    dates = pd.DatetimeIndex(mois) + UN_MOIS      # P&L de la décision de fin décembre réalisé fin janvier
    return dates, np.array(pnl_par_mois), np.array(evol_ptf), np.array(carry_par_mois), np.array(frais_par_mois)


def mesures(pnl, montant, carry, frais):
    """Statistiques par trajectoire, entrées en (nb_trajectoires, nb_mois)."""
    pnl, montant = np.atleast_2d(pnl), np.atleast_2d(montant)
    carry, frais = np.atleast_2d(carry), np.atleast_2d(frais)
    capital_debut = montant - pnl
    rdt = pnl / capital_debut
    nb_annees = rdt.shape[1] / 12
    rdt_cumule = montant[:, -1] / capital_debut[:, 0] - 1
    sommet = np.maximum.accumulate(montant, axis=1)
    return {
        "Rdt annuel": (1 + rdt_cumule) ** (1 / nb_annees) - 1,
        "Volatilité": rdt.std(axis=1) * np.sqrt(12),
        "Sharpe": rdt.mean(axis=1) / rdt.std(axis=1) * np.sqrt(12),
        "Max drawdown": (montant / sommet - 1).min(axis=1),
        "Mois positifs": (rdt > 0).mean(axis=1),
        "Frais / an": frais.sum(axis=1) / capital_debut.mean(axis=1) / nb_annees,
        "Carry / an": carry.sum(axis=1) / capital_debut.mean(axis=1) / nb_annees,
    }


groupes = decouper()
sans_frais = {cle: {**g, "frais": g["frais"] * 0} for cle, g in groupes.items()}     # même univers, frais nuls

dates, *avec = backtest(groupes)
_, *sans = backtest(sans_frais)
bench = [backtest(sans_frais, np.random.default_rng(i))[1:] for i in range(NB_TIRAGES)]
bench = [np.array(serie) for serie in zip(*bench)]          # pnl, montant, carry, frais : (tirages, mois)

# Tirages : moyenne des indicateurs et du portefeuille
versions = {"stratégie avec frais": avec, "stratégie sans frais": sans, "hasard sans frais": bench}
stats = pd.DataFrame({nom: {k: v.mean() for k, v in mesures(*series).items()} for nom, series in versions.items()})
stats.index.name = "indicateur"
print(f"{NB_TIRAGES} tirages\n{stats.round(4).to_string()}")

stats.to_csv(SORTIES / "backtest_stats.csv")
evolution = pd.DataFrame({"date": dates, **{nom: np.atleast_2d(series[1]).mean(axis=0) for nom, series in versions.items()}})
evolution["hasard bas"], evolution["hasard haut"] = np.percentile(bench[1], [2.5, 97.5], axis=0)     # IC 95 % des tirages
evolution.to_parquet(SORTIES / "backtest_evolution.parquet", index=False)
