import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

DOSSIER = Path(__file__).parent / "data"
SORTIES = Path(__file__).parent / "outputs"
TRANCHES = ["court", "moyen", "long"]
LIBELLES_TRANCHES = {"court": "< 3 ans", "moyen": "3 à 5 ans", "long": "> 5 ans"}
ECHELLE = ["", "AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-",
           "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"]
VERT, ROUGE = "#1a9850", "#d73027"

st.set_page_config(page_title="Bond Spread Prediction", layout="wide")
st.markdown("<style>.block-container {padding-top: 0.5rem; padding-bottom: 1rem} "
            "[data-testid='stHeader'] {background: transparent} "
            "[data-testid='stMetricValue'] {font-size: 1.5rem}</style>", unsafe_allow_html=True)
st.markdown("<h3 style='padding: 0'>Bond Spread Prediction</h3>", unsafe_allow_html=True)


def isin(cusip):
    """ISIN américain : 'US' + CUSIP + chiffre de contrôle (Luhn)."""
    chiffres = "".join(str(int(c, 36)) for c in "US" + cusip)
    total = 0
    for i, c in enumerate(reversed(chiffres)):
        n = int(c) * (2 if i % 2 == 0 else 1)
        total += n // 10 + n % 10
    return f"US{cusip}{(10 - total % 10) % 10}"


@st.cache_resource
def charger(version):
    """version : date de modification des sorties, pour relire après un nouveau modele.py."""
    buckets = pd.read_parquet(SORTIES / "buckets.parquet")
    obligations = pd.read_parquet(SORTIES / "obligations.parquet", columns=[   # colonnes utiles seulement : mémoire
        "cusip", "date", "bucket", "cs", "cs_suivant", "md_dur", "cran", "note_sp", "note_moody", "note_fitch",
        "prevision_interpolee", "ecart", "var_passee", "prevision_obligation", "bas_obligation", "haut_obligation"])
    dm = pd.read_csv(SORTIES / "diebold_mariano.csv")
    with open(SORTIES / "parametres.json", encoding="utf-8") as f:
        parametres = json.load(f)
    for table in (buckets, obligations):
        table[["classe", "tranche"]] = table["bucket"].str.split(" \\| ", expand=True)

    # Nom Bloomberg (ex. "JPM 4 ¼ 10/01/27") et ISIN de chaque obligation
    fiches = pd.DataFrame({"cusip": obligations["cusip"].unique()})
    fiches["isin"] = fiches["cusip"].map(isin)
    noms = pd.read_parquet(DOSSIER / "bloomberg.parquet", columns=["cusip", "name", "cpn"]).drop_duplicates("cusip")
    fiches = fiches.merge(noms, on="cusip", how="left")
    fiches["nom"] = fiches["name"].fillna(fiches["isin"])
    obligations = obligations.merge(fiches[["cusip", "isin", "nom", "cpn"]], on="cusip")
    return buckets, obligations, dm, parametres


@st.cache_resource
def charger_backtest(version):
    return pd.read_parquet(SORTIES / "backtest_evolution.parquet"), pd.read_csv(SORTIES / "backtest_stats.csv")


def voisins(x, centres):
    """Les deux centres qui entourent x et le poids du centre du bas (même règle que modele.py)."""
    x = min(max(x, centres[0]), centres[-1])
    haut = 1
    while haut < len(centres) - 1 and centres[haut] < x:
        haut += 1
    return haut - 1, haut, (centres[haut] - x) / (centres[haut] - centres[haut - 1])


def degrade(table, format_):
    """Carte de chaleur centrée sur 0 : vert en dessous, rouge au-dessus."""
    m = float(np.nanmax(np.abs(table.to_numpy())))
    return table.style.format(format_).background_gradient(cmap="RdYlGn_r", axis=None, vmin=-m, vmax=m)


buckets, obligations, dm, parametres = charger(os.path.getmtime(SORTIES / "parametres.json"))
CLASSES = [c[0] for c in parametres["classes"]]
CENTRES_NOTE = [c[3] for c in parametres["classes"]]
CENTRES_DUREE = parametres["centres_duree"]
dates = sorted(buckets["date"].unique())


def eligibles(o, passe):
    """Obligations du screener : sans spreads écrêtés par OSBAP, spreads sous 10 pb ni défauts."""
    doublon = o.groupby("cs")["cs"].transform("size") > 1
    ecrete = doublon & ((o["cs"] < o["cs"].quantile(0.01)) | (o["cs"] > o["cs"].quantile(0.99)))
    trop_bas = (o["cs"] < 0.001) | (o["cs"] * np.exp(-o["var_passee"]) < 0.001)    # ce mois ou le mois passé
    en_defaut = o["cran"] == 22
    if not passe:                    # statut Bloomberg actuel : information future à une date passée
        en_defaut = en_defaut | o["cpn"].isin(["DEFAULTED", "EXCHANGED"])
    return o[~(ecrete | trop_bas | en_defaut)]


def table_voisins(r, b):
    """Les 4 buckets voisins de l'interpolation et leur poids."""
    nb, nh, wn = voisins(r.cran, CENTRES_NOTE)
    db, dh, wd = voisins(r.md_dur, CENTRES_DUREE)
    lignes = []
    for i_note, poids_note in [(nb, wn), (nh, 1 - wn)]:
        for i_duree, poids_duree in [(db, wd), (dh, 1 - wd)]:
            prev = b.loc[b["bucket"] == CLASSES[i_note] + " | " + TRANCHES[i_duree], "prevision"].iloc[0]
            lignes.append({"bucket voisin": CLASSES[i_note] + ", " + LIBELLES_TRANCHES[TRANCHES[i_duree]],
                           "poids": poids_note * poids_duree * 100,
                           "variation (%)": (np.exp(prev) - 1) * 100})
    return pd.DataFrame(lignes).sort_values("poids", ascending=False)


def table_decomposition(r):
    """Prévision de l'obligation en variation log x 100 : buckets + correction."""
    k = parametres["correction"]
    morceaux = {"buckets voisins": r.prevision_interpolee,
                f"retour vers les pairs (écart {np.exp(r.ecart) - 1:+.0%})": k["ecart"] * r.ecart,
                f"retournement (mois passé {np.exp(r.var_passee) - 1:+.1%})": k["variation_passee"] * r.var_passee,
                "constante": k["constante"], "total": r.prevision_obligation}
    return pd.DataFrame({"composante": list(morceaux), "variation (log x 100)": [v * 100 for v in morceaux.values()]})


def choisir(cle, table):
    """Clic dans un screener : l'obligation cliquée devient celle de la fiche."""
    lignes = st.session_state[cle].selection.rows
    if lignes:
        st.session_state["obligation"] = table.iloc[lignes[0]]["cusip"]


def screener(table, titre, couleur, cle):
    st.markdown(f"**{titre}**")
    vue = table[["nom", "variation prévue"]].rename(columns={"nom": "obligation"})
    style = vue.style.format({"variation prévue": "{:+.1%}"}).map(lambda v: f"color: {couleur}",
                                                                  subset=["variation prévue"])
    # Une clé par liste et par obligation affichée : la case cochée suit la fiche
    obligation = st.session_state.get("obligation")
    cle = f"{cle} {hash(tuple(table['cusip']))} {obligation}"
    cochee = [i for i, c in enumerate(table["cusip"]) if c == obligation]
    st.dataframe(style, hide_index=True, height=207, width="stretch", key=cle, selection_mode="single-row",
                 selection_default={"selection": {"rows": cochee}}, on_select=lambda: choisir(cle, table))


onglets = st.tabs(["Dashboard", "Backtest"])

# Dashboard
with onglets[0]:
    gauche, droite = st.columns([1, 1.5], gap="large")
    c = gauche.columns(2)
    note_min, note_max = c[0].select_slider("Rating", options=ECHELLE[1:], value=("AAA", "D"), key="d_note")
    duree_min, duree_max = c[1].slider("Duration (ans)", 0.0, 30.0, (0.0, 30.0), step=0.5, key="d_duree")
    date = droite.select_slider("Date", options=dates, value=dates[-1], format_func=lambda d: pd.Timestamp(d).strftime("%m/%Y"))
    cible = pd.Timestamp(date) + pd.offsets.MonthEnd(1)
    passe = date != dates[-1]

    b = buckets[buckets["date"] == date].copy()
    b["variation"] = np.exp(b["prevision"]) - 1
    o = obligations[obligations["date"] == date].copy()

    gauche, droite = st.columns([1, 1.5], gap="large")
    with gauche:
        e = eligibles(o, passe)
        e = e[e["cran"].between(ECHELLE.index(note_min), ECHELLE.index(note_max)) & e["md_dur"].between(duree_min, duree_max)]
        e["variation prévue"] = np.exp(e["prevision_obligation"]) - 1
        longs = e.nsmallest(100, "variation prévue")
        shorts = e.nlargest(100, "variation prévue")
        if st.session_state.get("obligation") not in set(longs["cusip"]) | set(shorts["cusip"]) and len(longs):
            st.session_state["obligation"] = longs["cusip"].iloc[0]
        screener(longs, "Long : plus forte baisse de spread prévue", VERT, "longs")
        screener(shorts, "Short : plus forte hausse de spread prévue", ROUGE, "shorts")

    with droite:
        if st.session_state.get("obligation") in set(o["cusip"]):
            r = o[o["cusip"] == st.session_state["obligation"]].iloc[0]
            agences = " · ".join(f"{a} {n if pd.notna(n) else 'n.d.'}"
                                 for a, n in zip(["S&P", "Moody's", "Fitch"], [r.note_sp, r.note_moody, r.note_fitch]))
            st.markdown(f"**{r.nom}**")
            st.caption(f"{r['isin']} · Rating {ECHELLE[int(r.cran)]} ({agences}) · Duration {r.md_dur:.1f} ans · "
                       f"{r.classe}, {LIBELLES_TRANCHES[r.tranche]}")
            c = st.columns(5 if passe else 4)
            c[0].metric("Spread actuel", f"{r.cs:.2%}")
            c[1].metric(f"Prévu fin {cible:%m/%Y} ({np.exp(r.prevision_obligation) - 1:+.1%})",
                        f"{r.cs * np.exp(r.prevision_obligation):.2%}")
            c[2].metric("IC 95 % bas", f"{r.cs * np.exp(r.bas_obligation):.2%}")
            c[3].metric("IC 95 % haut", f"{r.cs * np.exp(r.haut_obligation):.2%}")
            if passe and pd.notna(r.cs_suivant):
                c[4].metric(f"Réalisé ({r.cs_suivant / r.cs - 1:+.1%})", f"{r.cs_suivant:.2%}")
            c = st.columns(2)
            c[0].dataframe(table_voisins(r, b), hide_index=True, width="stretch", row_height=24, column_config={
                "poids": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f %%"),
                "variation (%)": st.column_config.NumberColumn(format="%+.2f")})
            c[1].dataframe(table_decomposition(r), hide_index=True, width="stretch", row_height=24, column_config={
                "variation (log x 100)": st.column_config.NumberColumn(format="%+.2f")})
        carte_b = b.pivot(index="classe", columns="tranche", values="variation").loc[CLASSES, TRANCHES]
        carte_b.columns = [LIBELLES_TRANCHES[x] for x in TRANCHES]
        st.dataframe(degrade(carte_b, "{:+.1%}"), width="stretch", row_height=24)

@st.cache_resource
def evaluer(version):
    """Erreurs de prévision sur le test 2017-2024, calculées une seule fois pour tous les visiteurs."""
    t = obligations.loc[obligations["cs_suivant"].notna(), ["date", "bucket", "cs", "cs_suivant", "prevision_obligation"]]
    reel = np.log(t["cs_suivant"] / t["cs"]) * 100
    prevu = t["prevision_obligation"] * 100
    bouge = reel != 0
    juste = np.sign(prevu) == np.sign(reel)
    par_mois = pd.DataFrame({"date": t["date"], "juste": juste, "hausse": reel > 0, "prevu_hausse": prevu > 0})[bouge]
    g = par_mois.groupby("date").mean()
    hasard = g["hausse"] * g["prevu_hausse"] + (1 - g["hausse"]) * (1 - g["prevu_hausse"])
    _, pvalue_hit = stats.ttest_1samp(g["juste"] - hasard, 0)          # Pesaran-Timmermann par mois
    lisible = lambda v: "< 0.001" if v < 0.001 else f"{v:.3f}"
    tests = dm.set_index("perte")["p-value"]
    tableau = pd.DataFrame({
        "RMSE (%)": [f"{np.sqrt(((reel - prevu) ** 2).mean()):.2f}", f"{np.sqrt((reel ** 2).mean()):.2f}"],
        "MAE (%)": [f"{(reel - prevu).abs().mean():.2f}", f"{reel.abs().mean():.2f}"],
        "Hit ratio": [f"{juste[bouge].mean():.1%}", f"{(reel[bouge] < 0).mean():.1%}"],
        "p-value hit ratio": [lisible(pvalue_hit), ""],
        "p-value Diebold-Mariano quadratique": [lisible(tests["quadratique"]), ""],
        "p-value Diebold-Mariano absolue": [lisible(tests["absolue"]), ""]}, index=["Modèle", "Prévision naïve"])

    erreurs = pd.DataFrame({"bucket": t["bucket"], "modele": (reel - prevu) ** 2, "naif": reel ** 2}).groupby("bucket").mean()
    gain = (1 - np.sqrt(erreurs["modele"]) / np.sqrt(erreurs["naif"])).rename("gain").reset_index()
    gain[["classe", "tranche"]] = gain["bucket"].str.split(" \\| ", expand=True)
    carte = gain.pivot(index="classe", columns="tranche", values="gain").loc[CLASSES, TRANCHES]
    carte.columns = [LIBELLES_TRANCHES[x] for x in TRANCHES]
    realise = reel.groupby([t["bucket"], t["date"]]).median().rename("variation réalisée")
    return tableau, carte, realise


tableau, carte, realise = evaluer(os.path.getmtime(SORTIES / "parametres.json"))


def realise_contre_prevu(choix_bucket):
    prevu_bucket = buckets[buckets["bucket"] == choix_bucket].set_index("date")["prevision"].rename("variation prévue")
    return pd.concat([realise[choix_bucket], prevu_bucket * 100], axis=1).dropna()


# Backtest
with onglets[1]:
    st.subheader("Modèle contre prévision naïve, 2017-2024")
    st.table(tableau)
    c = st.columns([1, 1.6], gap="large")
    c[0].markdown("**Gain de RMSE par bucket**")
    c[0].dataframe(degrade(-carte, "{:+.1%}").format(lambda v: f"{-v:+.1%}"), width="stretch")
    with c[1]:
        choix_bucket = st.selectbox("Bucket", sorted(buckets["bucket"].unique()), key="b_bucket")
        lignes = realise_contre_prevu(choix_bucket).rename_axis("date").reset_index().melt("date", var_name="série")
        st.altair_chart(alt.Chart(lignes).mark_line().encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year")),
            y=alt.Y("value:Q", title="variation log (%)"),
            color=alt.Color("série:N", title=None, legend=alt.Legend(orient="bottom"),
                            scale=alt.Scale(range=["#0068c9", "#83c9ff"]))).properties(height=220), width="stretch")

    st.subheader("Stratégie long/short contre tirages aléatoires (moyenne de 100 tirages)")
    if not (SORTIES / "backtest_stats.csv").exists():
        st.info("Lancer backtest.py pour produire les résultats.")
    else:
        evolution, resume = charger_backtest(os.path.getmtime(SORTIES / "backtest_stats.csv"))
        couleurs = {"stratégie avec frais": ROUGE, "stratégie sans frais": "#f4a582", "hasard sans frais": "#1f77b4"}
        c = st.columns(3, gap="large")
        for colonne, series in zip(c, (["stratégie avec frais", "hasard sans frais"],
                                       ["stratégie avec frais", "stratégie sans frais"])):
            lignes = evolution.melt("date", series, var_name="série", value_name="montant")
            courbes = alt.Chart(lignes).mark_line().encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year")),
                y=alt.Y("montant:Q", title="portefeuille ($)", scale=alt.Scale(zero=False)),
                color=alt.Color("série:N", title=None, legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=series, range=[couleurs[s] for s in series])))
            if "hasard sans frais" in series and "hasard bas" in evolution:     # IC 95 % des tirages
                courbes = alt.Chart(evolution).mark_area(opacity=0.2, color=couleurs["hasard sans frais"]).encode(
                    x="date:T", y=alt.Y("hasard bas:Q", title="portefeuille ($)", scale=alt.Scale(zero=False)),
                    y2="hasard haut:Q") + courbes
            colonne.altair_chart(courbes.properties(height=300), width="stretch")
        with c[2]:
            res = resume.set_index("indicateur")
            format_ = lambda nom, v: f"{v:.2f}" if nom.startswith("Sharpe") else f"{v:.1%}"
            st.table(pd.DataFrame({col: [format_(nom, v) for nom, v in res[col].items()] for col in res.columns},
                                  index=res.index))
