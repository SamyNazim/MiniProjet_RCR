# Assistant des études (RAG) — Université X

Répond aux questions des étudiants à partir des seuls documents de `corpus_X/`, avec extraits exacts.

## Installation de A à Z

Prévoir une connexion Internet, plusieurs Go d'espace disque et au moins 8 Go de RAM.
Le projet demande Python 3.11 ou plus (testé avec 3.12).

### 1. Installer Python

Télécharger Python sur https://www.python.org/downloads/.
Sous Windows, cocher « Add python.exe to PATH » pendant l'installation.

### 2. Installer Ollama

Ollama est un logiciel séparé : `pip install -r requirements.txt` ne l'installe pas.

- **Windows ou macOS :** télécharger et lancer l'installateur depuis https://ollama.com/download.
- **Linux :** `curl -fsSL https://ollama.com/install.sh | sh`

Ouvrir un nouveau terminal et vérifier :

    ollama --version

### 3. Télécharger les modèles

Le modèle de recherche est obligatoire :

    ollama pull bge-m3

Choisir ensuite le modèle qui rédige les réponses (un seul suffit) :

| Modèle | Commande | Pour quel ordinateur |
| --- | --- | --- |
| `qwen3.5:4b` (par défaut) | `ollama pull qwen3.5:4b` | 8 Go de RAM, plus rapide |
| `qwen3.5:9b` | `ollama pull qwen3.5:9b` | 16 Go de RAM conseillés, plus précis lors de nos essais |

Vérifier que les modèles sont présents :

    ollama list

### 4. Récupérer le projet

Télécharger le dépôt (bouton « Code » > « Download ZIP » sur GitHub) et le décompresser,
ou le cloner avec Git. Ouvrir un terminal dans le dossier qui contient `app.py`.

### 5. Créer l'environnement Python

Windows (invite de commandes) :

    python -m venv .venv
    .venv\Scripts\activate.bat

Windows (PowerShell) :

    python -m venv .venv
    .venv\Scripts\Activate.ps1

Si PowerShell bloque le script : `Set-ExecutionPolicy -Scope Process RemoteSigned`.

macOS ou Linux :

    python3 -m venv .venv
    source .venv/bin/activate

### 6. Installer les dépendances

    pip install -r requirements.txt

### 7. Choisir le modèle 9b (facultatif)

Sans configuration, le projet utilise `qwen3.5:4b`. Pour utiliser `qwen3.5:9b`,
créer à côté de `app.py` un fichier `.env` contenant :

    LLM_MODEL=qwen3.5:9b

Vérifier que le fichier ne s'appelle pas `.env.txt`.

### 8. Lancer l'application

    streamlit run app.py

Le navigateur s'ouvre sur http://localhost:8501. La première question est plus lente :
l'index est créé et les modèles sont chargés.

Les fois suivantes, il suffit d'ouvrir un terminal dans le dossier, d'activer
l'environnement (étape 5, sans la commande `venv`) et de lancer l'étape 8.

### En cas de problème

- **« Service injoignable » :** ouvrir l'application Ollama, ou lancer `ollama serve` dans un autre terminal.
- **Modèle introuvable :** vérifier avec `ollama list` qu'il a été téléchargé.
- **Réponses très lentes ou erreur de mémoire :** fermer les autres applications ou utiliser `4b`.

## Choix du modèle

Résultats sur les 15 questions de test (mesures automatiques, sur la machine de test) :

| Indicateur | 9b | 4b |
| --- | --- | --- |
| Réponse ou refus à bon escient | 15/15 | 14/15 |
| Temps médian par réponse | environ 22 s | environ 10 s |

Ces questions ont aussi servi à ajuster les consignes : ces scores ne garantissent pas
la même qualité sur d'autres questions. Les temps dépendent de l'ordinateur.

## Tests et évaluation en ligne de commande

    python -m pytest -q
    python -m evaluation.evaluate run
    python -m evaluation.evaluate report

`run` utilise le modèle configuré et remplace `results.json` : copier les résultats à conserver avant.

L'index (`.index/`) est recalculé seulement si le corpus ou le modèle d'embeddings change.

## Organisation

| Fichier | Rôle |
| --- | --- |
| `rag/loader.py` | Lecture, métadonnées, découpage par section |
| `rag/embeddings.py` | Embeddings (Ollama) |
| `rag/index.py` | Chroma, BM25, fusion, exceptions liées |
| `rag/llm.py` | Ollama ou API compatible |
| `rag/pipeline.py` | Génération, vérification, refus |
| `app.py` | Interface |
| `evaluation/` | Comparaison LLM seul / RAG |
| `data/links.json` | Liens déclarés entre notes de service et règles |

Identifiant d'un passage : `DOC-007#horaires` (document, puis section).

## Fiabilité et limites

- Le modèle ne rédige pas les extraits : il désigne des numéros de phrases, le code affiche le texte source.
- Une affirmation est retirée si sa référence n'existe pas, si un nombre n'est pas dans les extraits,
  ou si le second contrôle par le LLM la rejette. Ce second contrôle peut se tromper.
- La détection des contradictions repose sur le LLM et n'a pas été testée avec un modèle réel.
- `MIN_SIMILARITY` (0,35) n'est pas calibré.
- Si la vérification échoue, seul le refus est affiché, sans les passages.

## Évaluation

`run` écrit `evaluation/results/results.json` et `manual.csv`. Remplir dans `manual.csv` :

| Colonne | Valeurs |
| --- | --- |
| `exactitude_llm`, `exactitude_rag` | correcte, partielle, incorrecte |
| `hallucination_llm`, `hallucination_rag` | oui, non |
| `refus_llm` | correct (a refusé ou répondu à bon escient), incorrect |
| `citation_justifie_rag` | oui, non (vide s'il n'y a pas de citation) |

Puis lancer `report`. Automatique : refus du RAG, sources, présence exacte des extraits, temps.
Manuel : exactitude, hallucinations, pertinence des citations.
`evaluation/corrections.json` corrige les références de Q05, Q08 et Q09 sans modifier le CSV.
