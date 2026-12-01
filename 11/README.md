# Cvičení 11 - Doporučovací systémy

Úloha 1: collaborative filtering (item-item). Úloha 2: content-based filtering na skladbách ze Spotify.

Obě úlohy navazují na 11. přednášku. V první doplníte chybějící hodnocení podle podobných produktů, ve druhé se z příznaků skladeb naučíte, co se jednomu uživateli líbí.

Potřebné knihovny: `numpy`, `pandas`, `scikit-learn`, `matplotlib`

## Úloha 1 - Collaborative filtering (item-item)

Matice z přednášky (snímek „Item-item: dva nejbližší sousedé“): řádky jsou produkty 1–6, sloupce uživatelé 1–12, `nan` znamená, že uživatel produkt nehodnotil.

```python
import numpy as np

n = np.nan
M = np.array([
    [1, n, 3, n, n, 5, n, n, 5, n, 4, n],
    [n, n, 5, 4, n, n, 4, n, n, 2, 1, 3],
    [2, 4, n, 1, 2, n, 3, n, 4, 3, 5, n],
    [n, 2, 4, n, 5, n, n, 4, n, n, 2, n],
    [n, n, 4, 3, 4, 2, n, n, n, n, 2, 5],
    [1, n, 3, n, 3, n, n, 2, n, n, 4, n],
])
```

Postup (snímky o centrované kosinové podobnosti a o item-item):

1. **Centrování.** Od každého řádku odečtěte průměr hodnocení, která produkt dostal (`np.nanmean`), a chybějící hodnoty pak nahraďte nulou. Nula teď znamená „průměrně“, ne „nejhorší hodnocení“.
2. **Podobnost.** Mezi centrovanými řádky spočítejte kosinovou podobnost. Výsledkem je matice 6 × 6.
3. **Předpověď.** Hodnocení produktu `i` uživatelem `x` je vážený průměr hodnocení, která uživatel `x` dal `k` nejpodobnějším produktům:

   r_xi = Σ s_ij · r_xj / Σ s_ij, sčítá se přes `k` sousedů `j`.

   Za sousedy berte jen produkty, které uživatel `x` hodnotil a které mají s produktem `i` **kladnou** podobnost.

Úkoly:

1. Napište funkci `predict(M, i, x, k=2)`, která vrátí předpověď hodnocení a seznam použitých sousedů. Když produkt nemá žádného vhodného souseda, vraťte průměrné hodnocení produktu `i`.
2. Ověřte výsledek z přednášky: vypište podobnosti produktu 1 se všemi produkty a předpověď pro produkt 1 a uživatele 5.
3. Funkcí doplňte **všechna** prázdná místa matice a vypište doplněnou matici (na dvě desetinná místa). Označte buňky, kde se použil průměr produktu, protože se nenašel soused.

Pozor na indexy: v přednášce se číslují produkty i uživatelé od 1, v Pythonu od 0.

## Úloha 2 - Content-based filtering: skladby ze Spotify

Data jsou v souboru `data.csv` v této složce (Kaggle, [Spotify Song Attributes](https://www.kaggle.com/datasets/geomack/spotifyclassification)): 2 017 skladeb, 13 příznaků ze Spotify API (`danceability`, `energy`, `tempo`, `duration_ms`, …) a sloupec `target`. Autor datasetu u každé skladby označil, jestli se mu líbí (1), nebo ne (0). Sloupce `song_title` a `artist` jako příznaky nepoužívejte.

Je to content-based filtering z přednášky: skladba je vektor příznaků a z hodnocení jednoho uživatele se učíme jeho profil, tedy vektor vah.

Načtení dat a rozdělení na trénovací a testovací část (rozdělení neměňte, ať jsou výsledky srovnatelné):

```python
import pandas as pd
from sklearn.model_selection import train_test_split

d = pd.read_csv("data.csv", index_col=0)
X = d.drop(columns=["target", "song_title", "artist"])
y = d["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42, stratify=y)
```

Příznaky mají velmi různé rozsahy (`duration_ms` v statisících, `danceability` mezi 0 a 1). Před logistickou regresí je proto převeďte do rozsahu 0–1 (`MinMaxScaler`). Minimum a maximum počítejte jen z trénovacích dat, s testovacími daty se nesmí nic učit.

Úkoly:

1. **Výchozí model.** Natrénujte logistickou regresi (`LogisticRegression`) na 13 normalizovaných příznacích, vypište její přesnost na testu a váhy jednotlivých příznaků (profil uživatele) seřazené podle velikosti. Co z vah plyne o vkusu uživatele?
2. **Jak se vkus mění s příznakem.** Pro každý příznak rozdělte skladby na pět stejně velkých skupin podle jeho hodnoty a vykreslete, jaký podíl skladeb v každé skupině se uživateli líbí:

   ```python
   skupiny = pd.qcut(d["tempo"], 5)
   d.groupby(skupiny, observed=True)["target"].mean().plot(kind="bar")
   ```

3. **Hledání.** Najděte příznak, u kterého je podle grafu vliv na vkus zřetelný, ale logistická regrese mu dala váhu blízko nuly. Vysvětlete, proč ho model „nevidí“. Pomůže připomenout si, jaký tvar má z = w₀ + w₁·x₁ + … + w₁₃·x₁₃ jako funkce jednoho příznaku.
4. **Nové příznaky.** Model nevyměníte, ale můžete mu přidat **nové příznaky** vypočtené z původních (feature engineering), které výsledek zlepší. Přidejte je jako nové sloupce do `X`, natrénujte logistickou regresi znovu a porovnejte přesnost a váhy s výchozím modelem. Logistická regrese s novými příznaky musí mít na testu **přesnost aspoň 73 %**. Jeden nový příznak na to stačit nebude, hledejte vztahy u více příznaků a zkuste i vlastní nápady.

   Nápověda, pokud nevíte, jak začít: logistická regrese umí u každého příznaku vyjádřit jen „čím víc, tím líp“ (kladná váha), nebo „čím víc, tím hůř“ (záporná váha). Vkus ale nemusí být takhle jednoduchý. Jaký nový příznak by modelu pomohl?

## Kontrola

| Úloha | Výsledek |
|---|---|
| 1: podobnosti produktu 1 s produkty 1–6 | 1.00, −0.18, 0.41, −0.10, −0.31, 0.59 |
| 1: předpověď produkt 1, uživatel 5 (sousedé 6 a 3) | asi 2.59 |
| 1: předpověď produkt 4, uživatel 4 | asi 3.51 |
| 1: buňky bez souseda (průměr produktu) | 9 |
| 2: logistická regrese, 13 příznaků, test | asi 65 % |
| 2: logistická regrese s jedním dobře zvoleným novým příznakem, test | asi 71 % |
| 2: logistická regrese s více novými příznaky, test | aspoň 73 % |

## Odevzdání

Složka `cv11` ve vašem repozitáři: notebook s úlohami 1 a 2 včetně výstupů, doplněné matice a grafů.
