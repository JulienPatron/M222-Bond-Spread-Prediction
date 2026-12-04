# App Streamlit : prévision à un mois des credit spreads corporate US, par bucket rating x duration et par obligation
# Lancement : streamlit run app.py   (après modele.py, qui écrit les fichiers lus ici)
# App locale uniquement : elle contient des données Bloomberg.
# Librairies : streamlit, altair, pandas, numpy, scipy, pyarrow

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

DOSSIER = Path(__file__).parent / "data"     # dossier data/ à côté de ce script
NOMS = DOSSIER / "noms_bloomberg.parquet"     # nom Bloomberg (ticker, coupon, échéance)
TRANCHES = ["court", "moyen", "long"]
LIBELLES_TRANCHES = {"court": "< 3 ans", "moyen": "3 à 5 ans", "long": "> 5 ans"}
ECHELLE = ["", "AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-",
           "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"]   # cran -> libellé (échelle S&P)

st.set_page_config(page_title="Credit spread outlook", layout="wide")


def isin(cusip):
    """ISIN américain : 'US' + CUSIP + chiffre de contrôle (algorithme de Luhn)."""
    chiffres = "".join(str(int(c, 36)) for c in "US" + cusip)
    total = 0
    for i, c in enumerate(reversed(chiffres)):
        n = int(c) * (2 if i % 2 == 0 else 1)
        total += n // 10 + n % 10
    return f"US{cusip}{(10 - total % 10) % 10}"


@st.cache_data
def charger(version):
    """version = date de modification des fichiers : l'app relit les données quand le script les réécrit."""
    buckets = pd.read_parquet(DOSSIER / "buckets.parquet")
    obligations = pd.read_parquet(DOSSIER / "obligations.parquet")
    historique = pd.read_parquet(DOSSIER / "historique.parquet")
    medianes = pd.read_parquet(DOSSIER / "medianes.parquet")
    historique = historique.merge(medianes[["date", "bucket", "spread_median"]], on=["date", "bucket"], how="left")
    dm = pd.read_csv(DOSSIER / "diebold_mariano.csv")
    with open(DOSSIER / "parametres.json", encoding="utf-8") as f:
        parametres = json.load(f)
    for table in (buckets, obligations):
        table[["classe", "tranche"]] = table["bucket"].str.split(" \\| ", expand=True)

    # Libellé lisible de chaque obligation pour la recherche
    fiches = pd.DataFrame({"cusip": obligations["cusip"].unique()})
    fiches["isin"] = fiches["cusip"].map(isin)
    if os.path.exists(NOMS):
        noms = pd.read_parquet(NOMS)
        fiches = fiches.merge(noms, on="cusip", how="left")
        # name Bloomberg = ticker, coupon, échéance (ex. "JPM 4 ¼ 10/01/27") ; cpn = type de coupon (FIXED, DEFAULTED...)
        fiches["libelle"] = fiches["name"].fillna("?") + " | " + fiches["isin"]
        fiches.loc[fiches["cpn"].notna() & (fiches["cpn"] != "FIXED"), "libelle"] += " | " + fiches["cpn"].str.lower()
    else:
        fiches["libelle"] = fiches["isin"]
        fiches["cpn"] = None
    obligations = obligations.merge(fiches[["cusip", "isin", "libelle", "cpn"]], on="cusip")
    return buckets, obligations, historique, dm, parametres


def voisins(x, centres):
    """Les deux centres qui entourent x et le poids du centre du bas (même règle que le script)."""
    x = min(max(x, centres[0]), centres[-1])
    haut = 1
    while haut < len(centres) - 1 and centres[haut] < x:
        haut += 1
    return haut - 1, haut, (centres[haut] - x) / (centres[haut] - centres[haut - 1])


def degrade(table, format_):
    """Carte de chaleur centrée sur 0 : vert en dessous, rouge au-dessus, blanc à 0."""
    m = float(np.nanmax(np.abs(table.to_numpy())))
    return table.style.format(format_).background_gradient(cmap="RdYlGn_r", axis=None, vmin=-m, vmax=m)


buckets, obligations, historique, dm, parametres = charger(os.path.getmtime(DOSSIER / "parametres.json"))
CLASSES = [c[0] for c in parametres["classes"]]
CENTRES_NOTE = [c[3] for c in parametres["classes"]]
CENTRES_DUREE = parametres["centres_duree"]

st.title("Credit spread outlook")
st.caption("ARIMAX par bucket (rating x duration) sur les composantes principales de 108 facteurs obligataires, "
           "prévision par obligation interpolée entre les 4 buckets voisins, plus une correction propre à l'obligation "
           "(retour vers ses pairs, retournement du mois précédent).")

# Date de la prévision : la dernière par défaut, ou une date passée pour comparer avec le réalisé
dates = sorted(buckets["date"].unique())
date = st.select_slider("Date de la prévision", options=dates, value=dates[-1],
                        format_func=lambda d: pd.Timestamp(d).strftime("%m/%Y"))
cible = pd.Timestamp(date) + pd.offsets.MonthEnd(1)
passe = date != dates[-1]
st.caption(f"Spreads au {pd.Timestamp(date):%d/%m/%Y}, prévision pour fin {cible:%m/%Y}."
           + (" Le réalisé est affiché." if passe else " Prévision hors échantillon."))

b = buckets[buckets["date"] == date].copy()
b["spread_prevu"] = b["spread_median"] * np.exp(b["prevision"])
b["variation"] = np.exp(b["prevision"]) - 1                    # variation relative prévue du spread
o = obligations[obligations["date"] == date].copy()


def graphique_obligation(r):
    """2 bandeaux sur le même axe du temps : spread, notes des trois agences."""
    h = historique[historique["cusip"] == r.cusip].sort_values("date").copy()
    h["spread"], h["médiane du bucket"], h["yield"] = h["cs"] * 100, h["spread_median"] * 100, h["ytm"] * 100
    for agence in ["sp", "moody", "fitch"]:
        h[f"note {agence}"] = h[f"cran_{agence}"].map(lambda c: ECHELLE[int(c)] if pd.notna(c) else "n.d.")
    infobulle = [alt.Tooltip("date:T", format="%m/%Y"), alt.Tooltip("spread:Q", format=".2f"),
                 alt.Tooltip("yield:Q", format=".2f"), alt.Tooltip("md_dur:Q", title="duration", format=".1f"),
                 "note sp:N", "note moody:N", "note fitch:N"]
    survol = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
    x = alt.X("date:T", title=None)
    largeur = 900

    def curseur(hauteur, avec_selection=False):
        """Ligne verticale commune aux 3 bandeaux, avec toutes les valeurs du mois survolé."""
        regle = alt.Chart(h).mark_rule(color="gray").encode(
            x=x, opacity=alt.condition(survol, alt.value(0.6), alt.value(0)), tooltip=infobulle
        ).properties(width=largeur, height=hauteur)
        return regle.add_params(survol) if avec_selection else regle     # la sélection n'est déclarée qu'une fois

    # 1. Spread : obligation, médiane de son bucket, prévisions passées, prévision du mois choisi avec intervalle
    nom_prevus = "prévision faite un mois avant (passé)"
    nom_actuel = f"prévision pour fin {cible:%m/%Y} et IC 95 %"
    legende = alt.Color("légende:N", title=None, legend=alt.Legend(orient="top", columns=2, labelLimit=400),
                        scale=alt.Scale(domain=["spread de l'obligation", "médiane de son bucket", nom_prevus, nom_actuel],
                                        range=["#1f77b4", "#aaaaaa", "#ff7f0e", "#d62728"]))
    p = obligations[obligations["cusip"] == r.cusip]
    prevus = pd.DataFrame({"date": p["date"] + pd.offsets.MonthEnd(1), "légende": nom_prevus,
                           "valeur": p["cs"] * np.exp(p["prevision_obligation"]) * 100})
    actuel = pd.DataFrame({"date": [cible], "légende": [nom_actuel], "valeur": [r.cs * np.exp(r.prevision_obligation) * 100],
                           "bas": [r.cs * np.exp(r.bas_obligation) * 100], "haut": [r.cs * np.exp(r.haut_obligation) * 100]})
    lignes = pd.concat([pd.DataFrame({"date": h["date"], "légende": "spread de l'obligation", "valeur": h["spread"]}),
                        pd.DataFrame({"date": h["date"], "légende": "médiane de son bucket", "valeur": h["médiane du bucket"]})])
    spread = alt.layer(
        alt.Chart(lignes).mark_line().encode(x=x, y=alt.Y("valeur:Q", title="spread (%)"), color=legende),
        alt.Chart(prevus).mark_point(size=14, filled=True, opacity=0.6).encode(x=x, y="valeur:Q", color=legende),
        alt.Chart(actuel).mark_rule(strokeWidth=2).encode(x=x, y="bas:Q", y2="haut:Q", color=legende),
        alt.Chart(actuel).mark_point(size=90, filled=True).encode(x=x, y="valeur:Q", color=legende),
        curseur(280, avec_selection=True)).properties(width=largeur, height=280, title="Spread (%)")

    # 2. Notes en escalier, AAA en haut, axe limité aux notes de l'obligation
    notes = h.melt("date", ["cran_sp", "cran_moody", "cran_fitch"], var_name="agence", value_name="cran").dropna()
    notes["agence"] = notes["agence"].map({"cran_sp": "S&P", "cran_moody": "Moody's", "cran_fitch": "Fitch"})
    bas, haut = (1, 22) if notes.empty else (max(1, int(notes["cran"].min()) - 1), min(22, int(notes["cran"].max()) + 1))
    etiquettes = "[" + ",".join(f"'{e}'" for e in ECHELLE) + "][datum.value]"
    lignes_notes = alt.Chart(notes).mark_line(interpolate="step-after", strokeWidth=2).encode(
        x=x, y=alt.Y("cran:Q", title="note", scale=alt.Scale(reverse=True, domain=[bas, haut]),
                     axis=alt.Axis(values=list(range(bas, haut + 1)), labelExpr=etiquettes)),
        color="agence:N")
    note = alt.layer(lignes_notes, curseur(180)).properties(width=largeur, height=180, title="Notes")

    st.altair_chart(alt.vconcat(spread, note).resolve_scale(x="shared", color="independent"), width="content")
    st.caption("Bleu : spread de l'obligation chaque fin de mois. Gris : médiane des spreads de son bucket. Points "
               "orange : pour chaque mois, le spread que le modèle prévoyait un mois plus tôt. Point rouge : la "
               "prévision du mois choisi, avec son intervalle de confiance à 95 % (trait vertical).")


onglets = st.tabs(["Grille des buckets", "Screener", "Fiche obligation", "Performance"])

# 1. Grille des buckets
with onglets[0]:
    # Une case par bucket : couleur = variation prévue (centrée sur 0), texte = toutes les infos du bucket
    g = b.copy()
    g["duration"] = g["tranche"].map(LIBELLES_TRANCHES)
    pct = lambda x: (x * 100).map("{:.2f}".format)
    g["titre"] = g["variation"].map("{:+.1%}".format)
    g["texte"] = (pct(g["spread_median"]) + " % → " + pct(g["spread_prevu"]) + " %\n"
                  + "IC 95 % : " + pct(g["spread_median"] * np.exp(g["bas"])) + " à "
                  + pct(g["spread_median"] * np.exp(g["haut"])) + " %\n"
                  + g["obligations"].map("{:.0f} obligations".format))
    if passe:
        g["texte"] += ("\nréalisé : " + (g["spread_median_suivant"] / g["spread_median"] - 1).map("{:+.1%}".format)
                       + " (" + pct(g["spread_median_suivant"]) + " %)")
    m = float(g["variation"].abs().max())
    base = alt.Chart(g).encode(
        x=alt.X("duration:N", sort=list(LIBELLES_TRANCHES.values()), title=None,
                axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=14, labelFontWeight="bold", ticks=False, domain=False)),
        y=alt.Y("classe:N", sort=CLASSES, title=None,
                axis=alt.Axis(labelFontSize=14, labelFontWeight="bold", ticks=False, domain=False, labelPadding=10)))
    cases = base.mark_rect(stroke="white", strokeWidth=3, cornerRadius=4).encode(
        color=alt.Color("variation:Q", legend=None,
                        scale=alt.Scale(scheme="redyellowgreen", reverse=True, domain=[-m, m])))
    encre = alt.condition(f"abs(datum.variation) > {0.6 * m}", alt.value("white"), alt.value("#222222"))
    titres = base.mark_text(fontSize=18, fontWeight="bold", baseline="middle", dy=-30).encode(text="titre:N", color=encre)
    textes = base.mark_text(lineBreak="\n", fontSize=12, lineHeight=16, baseline="top", dy=-14).encode(
        text="texte:N", color=encre)
    st.subheader(f"Spread médian par bucket : actuel et prévu pour fin {cible:%m/%Y}")
    st.altair_chart((cases + titres + textes).properties(height=6 * (130 if passe else 115)), width="stretch")
    st.caption("Dans chaque case : variation prévue (en % du spread actuel), spread médian actuel → prévu, intervalle de confiance à 95 % "
               "du spread prévu (en %), nombre d'obligations" + (", puis le réalisé." if passe else ".")
               + " Vert : resserrement prévu, rouge : écartement, couleur centrée sur 0. La grille montre la partie "
               "bucket du modèle, presque plate : les mouvements d'ensemble d'un bucket sont peu prévisibles à un mois. "
               "Ce qui est prévisible est propre à chaque obligation (retour vers ses pairs, retournement) : voir la "
               "fiche obligation et le screener.")

# 3. Fiche obligation
with onglets[2]:
    choix = st.selectbox(
        "Obligation", o.sort_values("libelle")["libelle"], index=None,
        placeholder="Tapez un ticker Bloomberg, un coupon, une échéance ou un ISIN, par exemple : JPM, BAC 5.65, 02/15/30, US00206R...")
    if choix:
        r = o[o["libelle"] == choix].iloc[0]
        # En-tête : identité de l'obligation
        st.markdown(f"#### {r.libelle}")
        noms_agences = ["S&P", "Moody's", "Fitch"]
        notes = [r.note_sp, r.note_moody, r.note_fitch]
        st.markdown(" &nbsp;·&nbsp; ".join(f"**{a}** {n if pd.notna(n) else 'n.d.'}" for a, n in zip(noms_agences, notes))
                    + f" &nbsp;|&nbsp; **Duration** {r.md_dur:.1f} ans &nbsp;|&nbsp; **Bucket** {r.classe}, "
                    + LIBELLES_TRANCHES[r.tranche])

        # Chiffres clés
        c = st.columns(5 if passe else 4)
        c[0].metric("Spread actuel", f"{r.cs:.2%}")
        c[1].metric(f"Prévu fin {cible:%m/%Y}", f"{r.cs * np.exp(r.prevision_obligation):.2%}",
                    f"{np.exp(r.prevision_obligation) - 1:+.1%}", delta_color="inverse")
        c[2].metric("IC 95 % : bas", f"{r.cs * np.exp(r.bas_obligation):.2%}")
        c[3].metric("IC 95 % : haut", f"{r.cs * np.exp(r.haut_obligation):.2%}")
        if passe and pd.notna(r.cs_suivant):
            c[4].metric("Réalisé", f"{r.cs_suivant:.2%}", f"{r.cs_suivant / r.cs - 1:+.1%}",
                        delta_color="inverse")

        # Les 4 buckets voisins utilisés par l'interpolation, même ceux de poids nul
        nb, nh, wn = voisins(r.cran, CENTRES_NOTE)
        db, dh, wd = voisins(r.md_dur, CENTRES_DUREE)
        lignes = []
        for i_note, poids_note in [(nb, wn), (nh, 1 - wn)]:
            for i_duree, poids_duree in [(db, wd), (dh, 1 - wd)]:
                prev = b.loc[b["bucket"] == CLASSES[i_note] + " | " + TRANCHES[i_duree], "prevision"].iloc[0]
                lignes.append({"bucket voisin": CLASSES[i_note] + ", " + LIBELLES_TRANCHES[TRANCHES[i_duree]],
                               "poids (%)": poids_note * poids_duree * 100,
                               "variation prévue (%)": (np.exp(prev) - 1) * 100})
        voisins_ = pd.DataFrame(lignes).sort_values("poids (%)", ascending=False)
        st.markdown("**Buckets voisins** (variation relative prévue de chaque bucket)")
        st.dataframe(voisins_, hide_index=True, width=700, column_config={
            "poids (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f %%"),
            "variation prévue (%)": st.column_config.NumberColumn(format="%+.2f")})

        # Décomposition de la prévision (en log x 100, proche du % : la somme peut différer d'un dixième)
        k = parametres["correction"]
        morceaux = {"buckets voisins (interpolation)": r.prevision_interpolee,
                    f"retour vers les pairs (écart au bucket {np.exp(r.ecart) - 1:+.0%})": k["ecart"] * r.ecart,
                    f"retournement (variation du mois {np.exp(r.var_passee) - 1:+.1%})": k["variation_passee"] * r.var_passee,
                    "constante": k["constante"]}
        decomposition = pd.DataFrame({"composante": list(morceaux),
                                      "variation prévue (%)": [v * 100 for v in morceaux.values()]})
        st.markdown("**Décomposition de la prévision**")
        st.dataframe(decomposition, hide_index=True, width=700, column_config={
            "variation prévue (%)": st.column_config.NumberColumn(format="%+.2f")})
        graphique_obligation(r)

# 4. Performance (test 2017-2024)
with onglets[3]:
    t = obligations.dropna(subset=["cs_suivant"])
    # Échelle relative : variations en log x 100 (proche du %), comparables entre une AAA à 0,5 % et une B à 4 %
    reel = np.log(t["cs_suivant"] / t["cs"]) * 100                                   # variation réalisée
    prevu = t["prevision_obligation"] * 100                                          # variation prévue
    bouge = reel != 0
    hausse = reel > 0
    juste = np.sign(prevu) == np.sign(reel)

    # Test du hit ratio (Pesaran-Timmermann par mois) : hit ratio du mois moins celui attendu par hasard
    par_mois = pd.DataFrame({"date": t["date"], "juste": juste, "hausse": hausse, "prevu_hausse": prevu > 0})[bouge]
    g = par_mois.groupby("date").mean()
    hasard = g["hausse"] * g["prevu_hausse"] + (1 - g["hausse"]) * (1 - g["prevu_hausse"])
    stat, pvalue = stats.ttest_1samp(g["juste"] - hasard, 0)

    lignes = [
        {"modèle": "Modèle", "RMSE (%)": f"{np.sqrt(((reel - prevu) ** 2).mean()):.2f}",
         "MAE (%)": f"{(reel - prevu).abs().mean():.2f}", "hit ratio": f"{juste[bouge].mean():.1%}",
         "p-value": "< 0.001" if pvalue < 0.001 else f"{pvalue:.3f}",
         "R² hors échantillon": f"{1 - ((reel - prevu) ** 2).sum() / (reel ** 2).sum():+.1%}",
         "R² si sens juste": f"{1 - ((reel - prevu)[juste] ** 2).sum() / (reel[juste] ** 2).sum():+.1%}"},
        {"modèle": "Random walk", "RMSE (%)": f"{np.sqrt((reel ** 2).mean()):.2f}",
         "MAE (%)": f"{reel.abs().mean():.2f}", "hit ratio": f"{(reel[bouge] < 0).mean():.1%}",
         "p-value": "", "R² hors échantillon": "", "R² si sens juste": ""}]
    st.subheader(f"1. Erreurs de prévision, 2017-2024 ({len(t):,} observations)".replace(",", " "))
    st.table(pd.DataFrame(lignes).set_index("modèle"))

    st.subheader("2. Différences significatives ? (Diebold-Mariano, p-values)")
    tests = dm.set_index("perte")["p-value"]
    lisible = lambda v: "< 0.001" if v < 0.001 else f"{v:.3f}"
    st.table(pd.DataFrame({"perte quadratique": [lisible(tests["quadratique"])],
                           "perte absolue": [lisible(tests["absolue"])]}, index=["Modèle contre random walk"]))
    st.caption("p-value sous 5 % : l'écart d'erreur est significatif. Le modèle bat nettement la random walk.")

    st.subheader("3. Gain de RMSE (en relatif) du modèle contre la random walk, par bucket")
    erreurs = pd.DataFrame({"bucket": t["bucket"], "modele": (reel - prevu) ** 2, "rw": reel ** 2})
    gain = erreurs.groupby("bucket").mean()
    gain = (1 - np.sqrt(gain["modele"]) / np.sqrt(gain["rw"])).rename("gain").reset_index()
    gain[["classe", "tranche"]] = gain["bucket"].str.split(" \\| ", expand=True)
    carte = gain.pivot(index="classe", columns="tranche", values="gain").loc[CLASSES, TRANCHES]
    carte.columns = [LIBELLES_TRANCHES[x] for x in TRANCHES]
    st.dataframe(degrade(-carte, "{:+.1%}").format(lambda v: f"{-v:+.1%}"), width="stretch")
    st.caption("Vert : le modèle fait mieux que la random walk. Rouge : moins bien.")

    st.subheader("4. Prévu contre réalisé pour un bucket")
    choix_bucket = st.selectbox("Bucket", sorted(buckets["bucket"].unique()))
    k = buckets[buckets["bucket"] == choix_bucket].dropna(subset=["spread_median_suivant"])
    st.markdown("**En variations** : variation mensuelle du spread")
    realise = (t[t["bucket"] == choix_bucket].assign(v=lambda x: np.log(x["cs_suivant"] / x["cs"]))
               .groupby("date")["v"].median().rename("variation réalisée"))
    prevu_bucket = buckets[buckets["bucket"] == choix_bucket].set_index("date")["prevision"].rename("variation prévue")
    st.line_chart(pd.concat([realise, prevu_bucket], axis=1).dropna() * 100, y_label="variation log (%)")
    st.markdown("**En niveaux** : spread médian du bucket")
    niveaux = pd.DataFrame({"spread médian réalisé": k["spread_median_suivant"].to_numpy(),
                            "spread médian prévu": (k["spread_median"] * np.exp(k["prevision"])).to_numpy()},
                           index=k["date"] + pd.offsets.MonthEnd(1)) * 100
    st.line_chart(niveaux, y_label="spread médian (%)")
    st.caption("Partie bucket du modèle seulement. En variations, elle prévoit des mouvements quasi nuls face aux "
               "mouvements réalisés. En niveaux, les deux courbes se confondent : la prévision reste collée au spread du mois précédent, comme la "
               "random walk.")

# 2. Screener : obligations les moins chères aux plus chères par rapport à leurs pairs
with onglets[1]:
    st.subheader("Screener : du plus bon marché au plus cher par rapport à son bucket")

    # Exclus : spreads écrêtés par OSBAP (même valeur exacte que d'autres titres, dans les 1 % extrêmes de la date),
    # notes D, et à la dernière date seulement le statut Bloomberg actuel (en défaut, échangée) : à une date passée,
    # ce statut serait de l'information future
    s = o.merge(b[["bucket", "spread_median"]], on="bucket")
    doublon = s.groupby("cs")["cs"].transform("size") > 1
    ecrete = doublon & ((s["cs"] < s["cs"].quantile(0.01)) | (s["cs"] > s["cs"].quantile(0.99)))
    en_defaut = s["cran"] == 22
    if not passe:
        en_defaut = en_defaut | s["cpn"].isin(["DEFAULTED", "EXCHANGED"])
    s = s[~(ecrete | en_defaut)]

    c = st.columns(3)
    notes_min, notes_max = c[0].select_slider("Note", options=ECHELLE[1:], value=("AAA", "D"))
    duree_min, duree_max = c[1].slider("Duration (ans)", 0.0, 30.0, (0.0, 30.0), step=0.5)
    plafond = float(np.ceil(s["cs"].max() * 100))         # plus grand spread restant à la date choisie
    spread_min, spread_max = c[2].slider("Spread (%)", 0.0, plafond, (0.0, plafond), step=0.25)

    s = s[s["cran"].between(ECHELLE.index(notes_min), ECHELLE.index(notes_max))
          & s["md_dur"].between(duree_min, duree_max) & (s["cs"] * 100).between(spread_min, spread_max)]
    s["écart au bucket"] = s["cs"] / s["spread_median"] - 1
    s["variation prévue"] = np.exp(s["prevision_obligation"]) - 1
    s["note"] = s["cran"].map(lambda n: ECHELLE[int(n)])
    colonnes = ["libelle", "note", "md_dur", "cs", "spread_median", "écart au bucket", "variation prévue"]
    if passe:
        s["variation réalisée"] = s["cs_suivant"] / s["cs"] - 1
        colonnes.append("variation réalisée")
    s = s.sort_values("écart au bucket", ascending=False)
    st.caption(f"{len(s):,} obligations. Écart au bucket : spread de l'obligation par rapport à la médiane de son "
               "bucket ; en haut, celles qui paient le plus au-dessus de leurs pairs.")
    st.dataframe(s[colonnes].head(500).rename(columns={"libelle": "obligation", "md_dur": "duration",
                                                       "cs": "spread", "spread_median": "médiane du bucket"})
                 .style.format({"duration": "{:.1f}", "spread": "{:.2%}", "médiane du bucket": "{:.2%}",
                                "écart au bucket": "{:+.0%}", "variation prévue": "{:+.1%}",
                                "variation réalisée": "{:+.1%}"}), width="stretch", hide_index=True)
