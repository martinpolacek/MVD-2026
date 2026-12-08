# Cvičení 12 - Soutěž: obor vědeckého článku ze zašpiněných dat

Závěrečný projekt na poslední dva týdny semestru. Je to soutěž: každý den můžete odevzdat předpovědi a hned vidíte své skóre na žebříčku.

**První tři místa dostanou známku bez zkoušky: 1. místo jedničku, 2. místo dvojku, 3. místo trojku.**

- Soutěž: **https://mvd-soutez.taila3ecdd.ts.net**
- Termín: **úterý 5. 1. 2027 ve 23:59**

Potřebné knihovny: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `sentence-transformers`, `transformers`, `torch`

## Úloha

Z abstraktu vědeckého článku určete, do kterého oboru článek patří. Oborů je 10:

| | | |
|---|---|---|
| strojové učení | počítačové vidění | zpracování jazyka |
| astrofyzika | částicová fyzika | matematika |
| biologie | ekonomie a finance | kvantová fyzika |
| pevné látky a materiály | | |

Háček je v trénovacích datech: **zhruba třetina z nich je špatně**. Některé texty mají špatnou značku, některé jsou v datech dvakrát a některé do datasetu vůbec nepatří. Které to jsou, nevíte. Kdo data dobře vyčistí, natrénuje lepší model.

Testovací data jsou čistá: správné obory zná jen hodnoticí server.

## Data

Ve složce `data/` (stáhnout je jde i ze soutěžního webu po přihlášení):

- `train.csv`: 33 000 trénovacích textů, sloupce `id`, `text`, `label`. Značky (`label`) jsou zašpiněné.
- `test.csv`: 20 000 testovacích textů, sloupce `id`, `text`.
- `sample_submission.csv`: vzor odevzdání (všude stejná třída).

Texty vycházejí z anglických abstraktů článků na arXivu, ale jsou přeformulované.

## Jak začít

Nejjednodušší model, který vytvoří platné odevzdání:

```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
print(train.label.value_counts())

vec = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=200_000)
X_train = vec.fit_transform(train.text)
X_test = vec.transform(test.text)

model = LogisticRegression(C=4, max_iter=2000).fit(X_train, train.label)
pd.DataFrame({"id": test.id, "label": model.predict(X_test)}).to_csv("odevzdani.csv", index=False)
```

Dostanete se tím zhruba na 79 %. To je pod hranicí splnění, zbytek je na vás.

## Odevzdání a žebříček

1. Na **https://mvd-soutez.taila3ecdd.ts.net** se přihlaste školním Google účtem (`@tul.cz`). Při prvním přihlášení zadáte kód předmětu, který řekne vyučující. Na žebříčku se ukazuje jen vaše křestní jméno.
2. Odevzdává se CSV se sloupci `id,label`: jeden řádek pro **každý** text z `test.csv` (20 000 řádků), `label` přesně jako v trénovacích datech (s diakritikou), kódování UTF-8.
3. Odevzdat můžete **nejvýš 2× denně**. Den se počítá od půlnoci do půlnoci. Soubor ve špatném formátu se odmítne a do limitu se nepočítá.

### Veřejná a skrytá část testu

Testovací texty jsou předem náhodně rozdělené na dvě části. **Které texty patří do které části, nevíte.**

- **Veřejná část (30 %):** její přesnost uvidíte hned po odevzdání. Podle ní se řadí průběžný žebříček.
- **Skrytá část (70 %):** její přesnost nikdo nevidí až do konce soutěže. **Podle ní se počítá konečné pořadí i hodnocení.**

Proč: kdo by ladil model podle veřejného skóre (zkoušel varianty, dokud mu náhodou nevyjde nejlíp), přizpůsobí se těm 6 000 textům a na zbytku může spadnout. Rozdíly kolem ±0,5 procentního bodu na veřejném žebříčku jsou z velké části náhoda. Spoléhejte víc na vlastní validaci.

Na konci si v „Moje odevzdání“ vyberte, která odevzdání se mají hodnotit (**nejvýš 2**, počítá se lepší z nich na skryté části). Když nevyberete nic, bere se poslední odevzdání.

## Co použít ze semestru

Nemusíte použít všechno, ale nejlepší řešení budou kombinovat víc věcí:

1. **Průzkum dat**: podíl tříd, délky textů, mapa embeddingů v 2D (t-SNE nebo UMAP, cv2). Prohlédněte si i samotné texty: některé chyby jsou vidět na první pohled.
2. **Čištění trénovacích dat**: hledejte, co do dat nepatří.
   - Téměř stejné texty: vyhledávání nejbližších sousedů ve vektorovém prostoru (cv5).
   - Texty, které nezapadají do své třídy: DBSCAN zvlášť v každé třídě (cv8), LOF nebo Isolation Forest (přednáška 12).
   - Špatné značky: text, jehož nejbližší sousedé mají jinou značku, nebo text, u kterého model naučený na ostatních datech (křížová validace) se značkou nesouhlasí.
   - Matice záměn mezi třídami: některé chyby nejsou náhodné.
3. **Příznaky a modely**: TF-IDF (cv4), Word2Vec (cv3), embeddingy předtrénovaných modelů (cv9, cv10), doučení (fine-tuning) jazykového modelu (cv9, cv10).
4. **Kombinace**: spojení více modelů a příznaků, například průměr pravděpodobností (podobně jako hybridní doporučování v přednášce 11).

Výpočty pouštějte na GPU na MetaCentru (cv1). Doporučené modely: `intfloat/multilingual-e5-large`, `BAAI/bge-m3`, k doučení třeba `intfloat/multilingual-e5-base` nebo `xlm-roberta-base`.

Pozor na validaci: když si část trénovacích dat odložíte na kontrolu, i ta má špinavé značky. Výsledek na ní je jen orientační, srovnávejte hlavně rozdíly mezi modely.

## Pravidla

- **Zakázáno:**
  - dohledávat texty nebo jejich obory na internetu (arXiv a podobně),
  - posílat testovací texty do online služeb (ChatGPT, Claude, Gemini a jejich API),
  - ručně označovat testovací data,
  - sdílet předpovědi nebo kód s ostatními,
  - odevzdávat z cizího účtu nebo z více účtů.
- **Povoleno:** libovolné předtrénované modely ke stažení (Hugging Face apod.) spuštěné u vás nebo na MetaCentru, ruční prohlížení a čištění trénovacích dat.
- Pracujete samostatně. Kód odevzdáte do svého repozitáře a výsledek musí jít z kódu zopakovat.

## Hodnocení

Rozhoduje přesnost (podíl správně určených oborů) na **skryté** části testu:

| přesnost | výsledek |
|---|---|
| alespoň 86 % | splněno |
| alespoň 90 % | vyřešeno |
| 1. místo na skrytém žebříčku | **známka 1 bez zkoušky** |
| 2. místo | **známka 2 bez zkoušky** |
| 3. místo | **známka 3 bez zkoušky** |

Známku za umístění dostane jen ten, kdo má aspoň splněno (86 %). Za 2. a 3. místo známku přijmout nemusíte. Kdo chce lepší, jde normálně na zkoušku.

Při shodě rozhoduje dřívější odevzdání. Umístění i hodnocení platí jen s kódem a zprávou v repozitáři, ze kterých jde výsledek zopakovat.

**Každý musí umět své řešení podrobně vysvětlit**: proč zvolil daný postup, jak funguje každý krok kódu a co z výsledků plyne. Kdo své řešení vysvětlit nedokáže, nemá úlohu splněnou a nemá nárok ani na známku za umístění.

Zpráva (README ve vašem repozitáři) je krátká a obsahuje:

- co jste v datech našli: jaké chyby, kolik jich zhruba je a jak jste je hledali (obrázek nebo dva),
- tabulku „krok → přesnost na veřejném žebříčku“: kolik přineslo čištění, kolik který model nebo kombinace,
- co nepomohlo.

**Termín:** úterý 5. 1. 2027 ve 23:59. Pak se odevzdávání uzavře a po kontrole se zveřejní konečné pořadí.
