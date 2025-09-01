# 🌟 SponsorMatch – Grupp 14

[![Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

SponsorMatch är en interaktiv app som hjälper föreningar att hitta sponsorer baserat på **geografisk närhet** och **storleksmatchning**.  
Byggd i **Streamlit**, med **pydeck (Deck.gl)** för kartvisualisering och **KMeans-klustring** för smartare matchning.

---

## ✨ Funktioner
- Välj förening från en lista (ingen registrering krävs)
- Automatisk radie (ökar tills minst X kandidater hittas)
- Matchning:
  - Avstånd (~60 % vikt)
  - Storlek (~40 % vikt)
  - Extra poäng via **KMeans** (unsupervised ML)
- Resultat:
  - Topp-N sponsorer i tabell
  - **Interaktiv karta** (pydeck)
  - Exportera till CSV
- Robust koordinathantering:
  - Komma-decimaler (`58,3` → `58.3`)
  - Lat/lon-swap per rad
  - SWEREF/RT90 → WGS84
  - Begränsad geokodning som sista utväg

---

## 🚀 Kom igång

1. Klona repot:
   ```bash
   git clone https://github.com/SVP-GU/group-project-grupp-14.git
   cd group-project-grupp-14
# Testtestapp
