@echo off
rem Double-clic pour lancer l app. Il faut seulement Python installe (case "Add python.exe to PATH" cochee).
cd /d "%~dp0"

echo Installation des librairies...
python -m pip install --quiet pandas numpy scipy statsmodels pyarrow streamlit altair

rem Premier lancement : le modele calcule les resultats lus par l app (environ 7 min)
if not exist "data\parametres.json" (
    echo Premier lancement : calcul du modele, environ 7 minutes...
    python modele.py
)

echo Ouverture de l app dans le navigateur. Fermer cette fenetre arrete l app.
python -m streamlit run app.py --server.address localhost
pause
